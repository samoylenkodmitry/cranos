use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::battery::{Battery, Flow, Supply, describe, describe_into, json, json_into};
use cranos_runtime::clock_rate::{First, text, text_into};
use cranos_runtime::config_backup_policy::{
    ConfigBundle, ConfigDomain, ConfigSection, ConfigStore, DryRunDiff, ExportMode,
};
use cranos_runtime::dnd_transfer_policy::{
    DndBroker, DndDirectionPolicy, DndError, DndGlobalPolicy, PersistedDndPolicy, decode_policy,
    decode_policy_into, sanitize_drop_filename, sanitize_drop_filename_ref, verify_payload_header,
    verify_payload_header_check, verify_payload_header_into,
};
use cranos_runtime::driver_sdk::{UsbEndpointDesc, UsbInterfaceDesc};
use cranos_runtime::elf::{Image, parse, parse_into};
use cranos_runtime::gpu_fault_recovery::{
    FaultRecoveryConfig, GpuClientRole, GpuEngine, GpuFaultController, GpuFaultKind,
};
use cranos_runtime::gpu_vas::{
    GpuAccessKind, GpuClientId, GpuMapFlags, GpuMapRequest, GpuMemAperture, GpuPageSize,
    GpuPhysSpan, GpuVasConfig, GpuVasManager,
};
use cranos_runtime::health::{Part, parts, parts_into};

const PAGE_4K: u64 = 4096;
use cranos_runtime::resource_quota::{
    HostCapacity, ResourceArbiter, WorkloadClass, WorkloadId, WorkloadSpec,
};
use cranos_runtime::usb_serial::{
    SerialChipset, UsbSerialConfigDescriptor, build_serial_config_descriptor,
    build_serial_config_descriptor_into, discover_serial_ports_from_interfaces,
    discover_serial_ports_from_interfaces_into, parse_usb_serial_config,
    parse_usb_serial_config_into,
};
use cranos_runtime::vr_spatial_workspace::{
    EyeHeightProfile, HostTransport, MAX_SAVED_PANELS, SavedPanelLayout, SpatialPose, SpatialQuat,
    SpatialVec3, VrSpatialWorkspace, WorkspaceLayoutSnapshot, decode_layout, encode_layout,
};

struct CountingAllocator;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                ALLOCS.with(|a| a.set(a.get().saturating_add(1)));
                BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                REALLOCS.with(|r| r.set(r.get().saturating_add(1)));
                BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOCS.with(|a| a.set(0));
    REALLOCS.with(|r| r.set(0));
    BYTES.with(|b| b.set(0));
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    (
        out,
        ALLOCS.with(|a| a.get()),
        REALLOCS.with(|r| r.get()),
        BYTES.with(|b| b.get()),
    )
}

fn build_synthetic_elf64(dynamic: bool, segs: &[(u32, u64, u64, u64, u64)]) -> Vec<u8> {
    let phoff = 64usize;
    let phentsize = 56usize;
    let mut data_off = phoff + segs.len() * phentsize;
    data_off = (data_off + 63) & !63;
    let max_end = segs
        .iter()
        .map(|s| data_off + s.2 as usize + s.3 as usize)
        .max()
        .unwrap_or(data_off + 64);
    let mut img = vec![0u8; max_end.max(data_off + 64)];
    img[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    img[4] = 2;
    img[5] = 1;
    img[6] = 1;
    img[16..18].copy_from_slice(&(if dynamic { 3u16 } else { 2u16 }).to_le_bytes());
    img[18..20].copy_from_slice(&62u16.to_le_bytes());
    img[20..24].copy_from_slice(&1u32.to_le_bytes());
    img[24..32].copy_from_slice(&0x40_1000u64.to_le_bytes());
    img[32..40].copy_from_slice(&(phoff as u64).to_le_bytes());
    img[52..54].copy_from_slice(&64u16.to_le_bytes());
    img[54..56].copy_from_slice(&(phentsize as u16).to_le_bytes());
    img[56..58].copy_from_slice(&(segs.len() as u16).to_le_bytes());
    for (i, &(p_type, flags, off_rel, vaddr, memsz)) in segs.iter().enumerate() {
        let ph = phoff + i * phentsize;
        let filesz = memsz.min(256);
        img[ph..ph + 4].copy_from_slice(&p_type.to_le_bytes());
        img[ph + 4..ph + 8].copy_from_slice(&(flags as u32).to_le_bytes());
        img[ph + 8..ph + 16].copy_from_slice(&(data_off as u64 + off_rel).to_le_bytes());
        img[ph + 16..ph + 24].copy_from_slice(&vaddr.to_le_bytes());
        img[ph + 24..ph + 32].copy_from_slice(&vaddr.to_le_bytes());
        img[ph + 32..ph + 40].copy_from_slice(&filesz.to_le_bytes());
        img[ph + 40..ph + 48].copy_from_slice(&memsz.to_le_bytes());
        img[ph + 48..ph + 56].copy_from_slice(&4096u64.to_le_bytes());
    }
    img
}

fn setup_vas_client(
    vas_mgr: &mut GpuVasManager,
    ctrl: &mut GpuFaultController,
    cid: GpuClientId,
    role: GpuClientRole,
    now_ns: u64,
) -> (cranos_runtime::gpu_vas::GpuVasId, u64) {
    let vid = vas_mgr
        .create_vas(cid, 0x2_0000_0000 + cid.0 * PAGE_4K, "client")
        .unwrap();
    let map = vas_mgr
        .map_auto(&GpuMapRequest {
            vas_id: vid,
            phys: GpuPhysSpan::new(
                GpuMemAperture::Vram,
                0x1000_0000 + cid.0 * (1 << 20),
                64 * PAGE_4K,
            )
            .unwrap(),
            page_size: GpuPageSize::Page4K,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();
    ctrl.register_client(cid, vid, role, now_ns).unwrap();
    (vid, map.gpu_va)
}

#[test]
fn bit_exact_parity_across_all_ten_modules() {
    // 1. gpu_fault_recovery
    {
        let mut vas_mgr = GpuVasManager::new(GpuVasConfig::default()).unwrap();
        let mut ctrl = GpuFaultController::new(FaultRecoveryConfig::default()).unwrap();
        let (_, va1) = setup_vas_client(
            &mut vas_mgr,
            &mut ctrl,
            GpuClientId(1),
            GpuClientRole::DesktopCompositor,
            100,
        );
        let (_, va2) = setup_vas_client(
            &mut vas_mgr,
            &mut ctrl,
            GpuClientId(2),
            GpuClientRole::VenusGuest,
            100,
        );
        let (_, va3) = setup_vas_client(
            &mut vas_mgr,
            &mut ctrl,
            GpuClientId(3),
            GpuClientRole::NativeShaderClient,
            100,
        );

        let sub1 = ctrl
            .submit(
                &mut vas_mgr,
                GpuClientId(1),
                &[(va1, 4096, GpuAccessKind::Read)],
                200,
                None,
            )
            .unwrap();
        let _sub2 = ctrl
            .submit(
                &mut vas_mgr,
                GpuClientId(2),
                &[(va2, 4096, GpuAccessKind::Write)],
                200,
                Some(10_000_000),
            )
            .unwrap();
        let _sub3 = ctrl
            .submit(
                &mut vas_mgr,
                GpuClientId(3),
                &[(va3, 4096, GpuAccessKind::Execute)],
                200,
                None,
            )
            .unwrap();
        ctrl.complete_submission(GpuClientId(1), sub1).unwrap();

        let _ = ctrl
            .handle_fault_and_confirm(
                &mut vas_mgr,
                Some(GpuClientId(3)),
                GpuFaultKind::Xid31MmuPageFault {
                    faulting_va: va3 + 0x100,
                    access: GpuAccessKind::Write,
                    engine: GpuEngine::Graphics,
                },
                300,
            )
            .unwrap();
        let mut wd_out = Vec::new();
        ctrl.poll_watchdog_into(&mut vas_mgr, 50_000_000, &mut wd_out);
        assert_eq!(wd_out.len(), 1);
        assert_eq!(ctrl.summary(50_000_000).active_clients, 1);

        let mut json_buf = String::new();
        ctrl.write_status_json(60_000_000, &mut json_buf);
        assert_eq!(json_buf, ctrl.status_json(60_000_000));
        assert_eq!(ctrl.ledger().chronological().len(), 2);
        let mut chron = Vec::new();
        ctrl.ledger().chronological_into(&mut chron);
        assert_eq!(chron, ctrl.ledger().chronological());

        let xid79 = ctrl
            .handle_fault_and_confirm(
                &mut vas_mgr,
                None,
                GpuFaultKind::Xid79FallenOffBus { detail: 0xDEAD },
                70_000_000,
            )
            .unwrap();
        assert_eq!(xid79.record.siblings_preserved, 0);
        assert!(!ctrl.is_device_lost());
        let mut json2 = String::new();
        ctrl.write_status_json(80_000_000, &mut json2);
        assert_eq!(json2, ctrl.status_json(80_000_000));
    }

    // 2. dnd_transfer_policy
    {
        let mut broker = DndBroker::new(DndGlobalPolicy::default()).unwrap();
        for cid in [42u32, 7, 19, 100, 1] {
            let mode = match cid % 5 {
                0 => DndDirectionPolicy::Disabled,
                1 => DndDirectionPolicy::ReceiveFromHostOnly,
                2 => DndDirectionPolicy::SendToHostOnly,
                3 => DndDirectionPolicy::HostBidirectional,
                _ => DndDirectionPolicy::BrokeredAll,
            };
            broker.set_container_policy(cid, mode).unwrap();
        }
        let mut enc_buf = String::new();
        broker.encode_policy_into(&mut enc_buf);
        assert_eq!(enc_buf, broker.encode_policy());
        let mut dec_into = PersistedDndPolicy::default();
        decode_policy_into(&enc_buf, &mut dec_into).unwrap();
        assert_eq!(dec_into, decode_policy(&enc_buf).unwrap());

        for name in [
            "report.pdf",
            "dir/sub.txt",
            "a/../b.txt",
            "bad\x00name.png",
            "../slash/bad\x01",
            " ",
            ".",
            "..",
            "./",
            "a/./b",
            "a./b",
            "....txt",
            "bad./\x00",
            "safe_café_img.jpg",
        ] {
            assert_eq!(
                sanitize_drop_filename_ref(name).map(str::to_owned),
                sanitize_drop_filename(name),
                "mismatch for {name:?}"
            );
        }
        let mut mime_buf = String::new();
        assert_eq!(
            verify_payload_header_into(" IMAGE/PNG ", b"\x89PNG\r\n\x1A\n", 1024, &mut mime_buf),
            Err(DndError::InvalidMimeType(
                "empty, padded, or oversized MIME"
            ))
        );
        assert!(
            verify_payload_header_into("Image/PNG", b"\x89PNG\r\n\x1A\nIHDR", 2048, &mut mime_buf)
                .is_ok()
        );
        assert_eq!(
            mime_buf,
            verify_payload_header("Image/PNG", b"\x89PNG\r\n\x1A\nIHDR", 2048)
                .unwrap()
                .normalized_mime
        );
        assert!(!verify_payload_header_check("Image/PNG", b"\x89PNG\r\n\x1A\nIHDR", 2048).unwrap());
    }

    // 3. config_backup_policy
    {
        let mut store = ConfigStore::new();
        for (idx, dom) in ConfigDomain::ALL.iter().enumerate() {
            let sec = ConfigSection::new(
                *dom,
                dom.default_magic(),
                1,
                false,
                vec![(idx as u8) ^ 0x5A; 256],
            )
            .unwrap();
            store.set_section(sec).unwrap();
        }
        let bundle = store
            .export_bundle(ExportMode::PortableNoSecrets, 1_700_000_123, None)
            .unwrap();
        let mut small_vec = Vec::with_capacity(16);
        bundle.encode_into(&mut small_vec).unwrap();
        assert_eq!(small_vec, bundle.encode().unwrap());

        let mut decoded_reuse = ConfigBundle::empty();
        ConfigBundle::decode_into(&small_vec, Some(&store), &mut decoded_reuse).unwrap();
        assert_eq!(
            decoded_reuse,
            ConfigBundle::decode_for_store(&small_vec, &store).unwrap()
        );
        assert_eq!(
            ConfigBundle::verify_wire(&small_vec, Some(&store)).unwrap(),
            ConfigDomain::ALL.len()
        );

        let mut target = ConfigStore::new();
        target
            .set_section(
                ConfigSection::new(
                    ConfigDomain::AudioAndMedia,
                    ConfigDomain::AudioAndMedia.default_magic(),
                    1,
                    false,
                    vec![0xFF; 32],
                )
                .unwrap(),
            )
            .unwrap();
        let mut diff = DryRunDiff::default();
        target.preview_restore_into(&bundle, &mut diff);
        assert_eq!(diff, target.preview_restore(&bundle));
    }

    // 4. resource_quota
    {
        let cap = HostCapacity::from_hardware(32_768, 8);
        let mut arb = ResourceArbiter::new(cap);
        arb.register(WorkloadSpec::from_host(
            WorkloadId(1),
            "desktop",
            WorkloadClass::ProtectedHost,
            &cap,
        ))
        .unwrap();
        arb.register(WorkloadSpec::from_host(
            WorkloadId(2),
            "vm\"1\\2\n\t\u{0085}x",
            WorkloadClass::FocusedForeground,
            &cap,
        ))
        .unwrap();
        arb.register(WorkloadSpec::from_host(
            WorkloadId(3),
            "bg-worker",
            WorkloadClass::ActiveBackground,
            &cap,
        ))
        .unwrap();
        let mut json_buf = String::with_capacity(8);
        arb.last_report().write_json_into(&mut json_buf);
        assert_eq!(json_buf, arb.last_report().to_json());
        assert!(json_buf.contains("vm\\\"1\\\\2\\n\\t x"));
    }

    // 5. usb_serial::descriptor
    {
        let mut desc_out = Vec::new();
        let mut parsed_out = UsbSerialConfigDescriptor::empty();
        for &(chipset, vid, pid) in &[
            (SerialChipset::CdcAcm, 0x2341u16, 0x0043u16),
            (
                SerialChipset::Ftdi(cranos_runtime::usb_serial::FtdiVariant::Ft232h),
                0x0403,
                0x6014,
            ),
            (SerialChipset::Cp210x, 0x10C4, 0xEA60),
        ] {
            for ports in 1..=4u8 {
                let ref_bytes = build_serial_config_descriptor(chipset, ports, 512, 512);
                build_serial_config_descriptor_into(chipset, ports, 512, 512, &mut desc_out);
                assert_eq!(desc_out, ref_bytes);
                let ref_cfg = parse_usb_serial_config(vid, pid, &ref_bytes).unwrap();
                parse_usb_serial_config_into(vid, pid, &desc_out, &mut parsed_out).unwrap();
                assert_eq!(parsed_out, ref_cfg);
            }
        }
        let mut ifaces = Vec::new();
        for i in 0..18u8 {
            ifaces.push(UsbInterfaceDesc {
                vendor_id: 0x0403,
                product_id: 0x6014,
                interface: i,
                class: if i < 2 { 0xFF } else { 0x00 },
                subclass: 0,
                protocol: 0,
                speed: 3,
                device_interface_count: 18,
                endpoints: vec![
                    UsbEndpointDesc {
                        ep_addr: 0x81,
                        attrs: 2,
                        mps: 512,
                        burst: 0,
                        interval: 0,
                    },
                    UsbEndpointDesc {
                        ep_addr: 0x02,
                        attrs: 2,
                        mps: 512,
                        burst: 0,
                        interval: 0,
                    },
                ],
            });
        }
        discover_serial_ports_from_interfaces_into(0x0403, 0x6014, &ifaces, &mut parsed_out)
            .unwrap();
        assert_eq!(
            parsed_out,
            discover_serial_ports_from_interfaces(0x0403, 0x6014, &ifaces).unwrap()
        );
    }

    // 6. vr_spatial_workspace::persistence
    {
        let panels = vec![
            SavedPanelLayout {
                host_key: String::from("cranos-wifi"),
                panel_key: String::from("desktop"),
                pose: SpatialPose {
                    position: SpatialVec3::new(0.1, 1.6, -2.0),
                    orientation: SpatialQuat::IDENTITY,
                    scale: 1.25,
                    curvature_rad: 0.25,
                },
            },
            SavedPanelLayout {
                host_key: String::from("macos-usb"),
                panel_key: String::from("win:42"),
                pose: SpatialPose {
                    position: SpatialVec3::new(-1.1, 1.55, -1.9),
                    orientation: SpatialQuat::from_yaw(0.35),
                    scale: 1.0,
                    curvature_rad: 0.0,
                },
            },
        ];
        let snap = WorkspaceLayoutSnapshot {
            eye_profile: EyeHeightProfile::Custom(1.425),
            panels: panels.clone(),
        };
        let mut s_into = String::new();
        snap.encode_into(&mut s_into).unwrap();
        assert_eq!(s_into, encode_layout(snap.eye_profile, &panels).unwrap());
        let mut dec_into = WorkspaceLayoutSnapshot::empty();
        WorkspaceLayoutSnapshot::decode_into(&s_into, &mut dec_into).unwrap();
        assert_eq!(dec_into, decode_layout(&s_into).unwrap());

        let mut ws = VrSpatialWorkspace::new(EyeHeightProfile::Standing).unwrap();
        let hid = ws
            .register_host(
                "cranos-wifi",
                "CranOS",
                HostTransport::WifiLan,
                [1920, 1080],
            )
            .unwrap();
        ws.lift_window(hid, 9, None, "Browser", [1280, 720])
            .unwrap();
        let mut ws_enc = String::new();
        ws.export_layout_into(&mut ws_enc).unwrap();
        assert_eq!(ws_enc, ws.export_layout().unwrap());
    }

    // 7. health
    {
        let report = "\
  [OK] CPU thermal: 44 C @ 3600 MHz
  [WARN] CPU thermal: 88 C @ 2200 MHz
  [CRITICAL] CPU MCA 1 uncorrected
  [OK] CPU MCA clean
  [WARN] nvme0 'Samsung 990': err_log=4 wear=5% temp=45C
  [OK] nvme1 '': temp=32C
  [OK] PCIe clean
  [WARN] ACPI error
  [OK] Network: link UP
  [CRITICAL] Security: AIR-GAP active
  [OK] Volumes: 2 mounted
  [WARN] Unexpected firmware sensor
";
        let expected: Vec<Part> = parts(report);
        let mut reused = Vec::new();
        parts_into(report, &mut reused);
        assert_eq!(reused, expected);
        parts_into("[OK] PCIe ok\n[CRITICAL] GPU thermal: 99 C\n", &mut reused);
        assert_eq!(
            reused,
            parts("[OK] PCIe ok\n[CRITICAL] GPU thermal: 99 C\n")
        );
    }

    // 8. elf
    {
        let img_bytes = build_synthetic_elf64(
            true,
            &[
                (1, 5, 0, 0x40_0000, 128),
                (6, 4, 0, 0x40_0040, 56),
                (1, 6, 256, 0x40_2000, 512),
                (1, 4, 0, 0x40_4000, 0),
            ],
        );
        let expected = parse(&img_bytes).unwrap();
        let mut reused = Image::default();
        parse_into(&img_bytes, &mut reused).unwrap();
        assert_eq!(reused, expected);
    }

    // 9. battery
    {
        let cases = [
            Supply {
                plugged: false,
                battery: None,
            },
            Supply {
                plugged: true,
                battery: None,
            },
            Supply {
                plugged: false,
                battery: Some(Battery {
                    percent: 72,
                    flow: Flow::Out,
                    minutes: Some(185),
                    health_percent: Some(93),
                }),
            },
            Supply {
                plugged: false,
                battery: Some(Battery {
                    percent: 14,
                    flow: Flow::Out,
                    minutes: Some(2000),
                    health_percent: None,
                }),
            },
            Supply {
                plugged: true,
                battery: Some(Battery {
                    percent: 51,
                    flow: Flow::Charging,
                    minutes: Some(64),
                    health_percent: Some(88),
                }),
            },
            Supply {
                plugged: true,
                battery: Some(Battery {
                    percent: 100,
                    flow: Flow::Rest,
                    minutes: None,
                    health_percent: Some(100),
                }),
            },
            Supply {
                plugged: true,
                battery: Some(Battery {
                    percent: 80,
                    flow: Flow::Rest,
                    minutes: None,
                    health_percent: None,
                }),
            },
        ];
        let mut d_buf = String::new();
        let mut j_buf = String::new();
        for s in cases {
            describe_into(s, &mut d_buf);
            json_into(s, &mut j_buf);
            assert_eq!(d_buf, describe(s));
            assert_eq!(j_buf, json(s));
        }
    }

    // 10. clock_rate
    {
        let mut c_buf = String::new();
        for src in [
            "crystal",
            "base_mhz",
            "amd_p0",
            "hypervisor",
            "pit",
            "other",
        ] {
            for agree in [false, true] {
                for runs in [false, true] {
                    for timer in [0u64, 3_600_000_000, 3_595_100_000] {
                        let first = First {
                            hz: 3_500_400_000,
                            agree,
                        };
                        text_into(src, first, timer, 3_600_000_000, runs, &mut c_buf);
                        assert_eq!(c_buf, text(src, first, timer, 3_600_000_000, runs));
                    }
                }
            }
        }
    }
}

#[test]
fn steady_state_zero_allocations_across_all_ten_modules() {
    // 1. gpu_fault_recovery: client churn + submit/complete + poll_watchdog_into + fault/confirm + status_json = 0 allocs
    let mut vas_mgr = GpuVasManager::new(GpuVasConfig::default()).unwrap();
    let mut ctrl = GpuFaultController::new(FaultRecoveryConfig::default()).unwrap();
    let mut vas_ids = Vec::new();
    let mut gpu_vas = Vec::new();
    for id in 1..=8u64 {
        let vid = vas_mgr
            .create_vas(GpuClientId(id), 0x2_0000_0000 + id * PAGE_4K, "c")
            .unwrap();
        let m = vas_mgr
            .map_auto(&GpuMapRequest {
                vas_id: vid,
                phys: GpuPhysSpan::new(
                    GpuMemAperture::Vram,
                    0x1000_0000 + id * (1 << 20),
                    8 * PAGE_4K,
                )
                .unwrap(),
                page_size: GpuPageSize::Page4K,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            })
            .unwrap();
        vas_ids.push(vid);
        gpu_vas.push(m.gpu_va);
    }
    // Pre-warm channel slots, history slots, pending_reclaims, and JSON buffer.
    for i in 0..8u64 {
        ctrl.register_client(
            GpuClientId(i + 1),
            vas_ids[i as usize],
            GpuClientRole::VenusGuest,
            100,
        )
        .unwrap();
    }
    for i in 0..8u64 {
        let _ = ctrl
            .handle_fault_and_confirm(
                &mut vas_mgr,
                Some(GpuClientId(i + 1)),
                GpuFaultKind::Xid13GraphicsException {
                    engine: GpuEngine::Graphics,
                    detail: 1,
                },
                200 + i,
            )
            .unwrap();
        ctrl.clear_quarantine(GpuClientId(i + 1));
        vas_ids[i as usize] = vas_mgr
            .create_vas(GpuClientId(i + 1), 0x3_0000_0000 + (i + 1) * PAGE_4K, "c")
            .unwrap();
        gpu_vas[i as usize] = vas_mgr
            .map_auto(&GpuMapRequest {
                vas_id: vas_ids[i as usize],
                phys: GpuPhysSpan::new(
                    GpuMemAperture::Vram,
                    0x2000_0000 + (i + 1) * (1 << 20),
                    8 * PAGE_4K,
                )
                .unwrap(),
                page_size: GpuPageSize::Page4K,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            })
            .unwrap()
            .gpu_va;
    }
    let mut wd_buf = Vec::with_capacity(8);
    let mut gf_json = String::with_capacity(16384);
    let (_, a1, r1, b1) = measure_allocs(|| {
        let mut acc = 0usize;
        for step in 0..200u64 {
            let slot = (step % 8) as usize;
            let cid = GpuClientId((slot + 1) as u64);
            ctrl.register_client(cid, vas_ids[slot], GpuClientRole::VenusGuest, 1000 + step)
                .unwrap();
            let sid = ctrl
                .submit(
                    &mut vas_mgr,
                    cid,
                    &[(gpu_vas[slot], 4096, GpuAccessKind::Read)],
                    1000 + step,
                    None,
                )
                .unwrap();
            ctrl.poll_watchdog_into(&mut vas_mgr, 1000 + step, &mut wd_buf);
            ctrl.complete_submission(cid, sid).unwrap();
            ctrl.unregister_client(cid).unwrap();
            ctrl.write_status_json(1000 + step, &mut gf_json);
            acc += gf_json.len();
        }
        acc
    });
    assert_eq!(
        (a1, r1, b1),
        (0, 0, 0),
        "gpu_fault_recovery allocated {a1}/{r1}/{b1}"
    );

    // 2. dnd_transfer_policy: updates, sanitize_ref, header_into, encode_into, decode_into = 0 allocs
    let mut broker = DndBroker::default();
    for cid in 1..=16u32 {
        broker
            .set_container_policy(cid, DndDirectionPolicy::HostBidirectional)
            .unwrap();
    }
    let mut dnd_enc = String::with_capacity(2048);
    let mut dnd_dec = PersistedDndPolicy::default();
    dnd_dec.container_policies.reserve(32);
    let mut dnd_mime = String::with_capacity(64);
    let (_, a2, r2, b2) = measure_allocs(|| {
        let mut acc = 0usize;
        for step in 0..500u32 {
            let cid = (step % 16) + 1;
            let mode = if step % 2 == 0 {
                DndDirectionPolicy::HostBidirectional
            } else {
                DndDirectionPolicy::BrokeredAll
            };
            broker.set_container_policy(cid, mode).unwrap();
            let f = sanitize_drop_filename_ref("photo_frame_01.png").unwrap();
            let _ = verify_payload_header_into(
                "image/png",
                b"\x89PNG\r\n\x1A\nIHDR",
                4096,
                &mut dnd_mime,
            )
            .unwrap();
            let _ = verify_payload_header_check("application/pdf", b"%PDF-1.7\n", 8192).unwrap();
            dnd_enc.clear();
            broker.encode_policy_into(&mut dnd_enc);
            decode_policy_into(&dnd_enc, &mut dnd_dec).unwrap();
            acc += f.len() + dnd_dec.container_policies.len();
        }
        acc
    });
    assert_eq!(
        (a2, r2, b2),
        (0, 0, 0),
        "dnd_transfer_policy allocated {a2}/{r2}/{b2}"
    );

    // 3. config_backup_policy: encode_into + verify_wire + decode_into + preview_restore_into = 0 allocs
    let mut cfg_store = ConfigStore::new();
    for dom in ConfigDomain::ALL {
        cfg_store
            .set_section(
                ConfigSection::new(dom, dom.default_magic(), 1, false, vec![0xA5; 512]).unwrap(),
            )
            .unwrap();
    }
    let bundle = cfg_store
        .export_bundle(ExportMode::PortableNoSecrets, 1_700_000_000, None)
        .unwrap();
    let mut cfg_wire = Vec::with_capacity(8192);
    bundle.encode_into(&mut cfg_wire).unwrap();
    let mut cfg_dec = ConfigBundle::empty();
    ConfigBundle::decode_into(&cfg_wire, Some(&cfg_store), &mut cfg_dec).unwrap();
    let mut cfg_diff = DryRunDiff {
        added: Vec::with_capacity(8),
        updated: Vec::with_capacity(8),
        unchanged: Vec::with_capacity(8),
        rejected_incompatible: Vec::with_capacity(8),
    };
    let (_, a3, r3, b3) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..300 {
            bundle.encode_into(&mut cfg_wire).unwrap();
            let n = ConfigBundle::verify_wire(&cfg_wire, Some(&cfg_store)).unwrap();
            ConfigBundle::decode_into(&cfg_wire, Some(&cfg_store), &mut cfg_dec).unwrap();
            cfg_store.preview_restore_into(&cfg_dec, &mut cfg_diff);
            acc += n + cfg_diff.unchanged.len();
        }
        acc
    });
    assert_eq!(
        (a3, r3, b3),
        (0, 0, 0),
        "config_backup_policy allocated {a3}/{r3}/{b3}"
    );

    // 4. resource_quota: update_resident_in_place + set_focus_in_place + write_json_into = 0 allocs
    let qcap = HostCapacity::from_hardware(32_768, 8);
    let mut qarb = ResourceArbiter::new(qcap);
    qarb.register_in_place(WorkloadSpec::from_host(
        WorkloadId(1),
        "desktop",
        WorkloadClass::ProtectedHost,
        &qcap,
    ))
    .unwrap();
    for id in 2..=6u64 {
        qarb.register_in_place(WorkloadSpec::from_host(
            WorkloadId(id),
            &format!("container-{id}"),
            if id == 2 {
                WorkloadClass::FocusedForeground
            } else {
                WorkloadClass::ActiveBackground
            },
            &qcap,
        ))
        .unwrap();
    }
    let mut q_json = String::with_capacity(4096);
    qarb.last_report().write_json_into(&mut q_json);
    let (_, a4, r4, b4) = measure_allocs(|| {
        let mut acc = 0usize;
        for step in 0..500u64 {
            let id = WorkloadId(2 + (step % 5));
            qarb.update_resident_in_place(id, 1024 + (step % 512))
                .unwrap();
            qarb.set_focus_in_place(id).unwrap();
            qarb.last_report().write_json_into(&mut q_json);
            acc += q_json.len();
        }
        acc
    });
    assert_eq!(
        (a4, r4, b4),
        (0, 0, 0),
        "resource_quota allocated {a4}/{r4}/{b4}"
    );

    // 5. usb_serial::descriptor: build_into + parse_into + discover_into = 0 allocs
    let mut usb_wire = Vec::with_capacity(512);
    let mut usb_desc = UsbSerialConfigDescriptor::empty();
    usb_desc.ports.reserve(8);
    let ifaces: Vec<UsbInterfaceDesc> = (0..4u8)
        .map(|i| UsbInterfaceDesc {
            vendor_id: 0x10C4,
            product_id: 0xEA60,
            interface: i,
            class: 0xFF,
            subclass: 0,
            protocol: 0,
            speed: 3,
            device_interface_count: 4,
            endpoints: vec![
                UsbEndpointDesc {
                    ep_addr: 0x81 + i * 2,
                    attrs: 2,
                    mps: 512,
                    burst: 0,
                    interval: 0,
                },
                UsbEndpointDesc {
                    ep_addr: 0x02 + i * 2,
                    attrs: 2,
                    mps: 512,
                    burst: 0,
                    interval: 0,
                },
            ],
        })
        .collect();
    let (_, a5, r5, b5) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..1_000 {
            build_serial_config_descriptor_into(SerialChipset::CdcAcm, 4, 512, 512, &mut usb_wire);
            parse_usb_serial_config_into(0x2341, 0x0043, &usb_wire, &mut usb_desc).unwrap();
            acc += usb_desc.ports.len();
            discover_serial_ports_from_interfaces_into(0x10C4, 0xEA60, &ifaces, &mut usb_desc)
                .unwrap();
            acc += usb_desc.ports.len();
        }
        acc
    });
    assert_eq!(
        (a5, r5, b5),
        (0, 0, 0),
        "usb_serial::descriptor allocated {a5}/{r5}/{b5}"
    );

    // 6. vr_spatial_workspace::persistence: encode_into + decode_into + export_layout_into = 0 allocs
    let mut vr_ws = VrSpatialWorkspace::new(EyeHeightProfile::Standing).unwrap();
    let vr_hid = vr_ws
        .register_host(
            "cranos-wifi",
            "CranOS",
            HostTransport::WifiLan,
            [1920, 1080],
        )
        .unwrap();
    for w in 1..=4u32 {
        vr_ws
            .lift_window(vr_hid, w, None, "Win", [1280, 720])
            .unwrap();
    }
    let mut vr_str = String::with_capacity(4096);
    vr_ws.export_layout_into(&mut vr_str).unwrap();
    let mut vr_snap = WorkspaceLayoutSnapshot::empty();
    WorkspaceLayoutSnapshot::decode_into(&vr_str, &mut vr_snap).unwrap();
    let (_, a6, r6, b6) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..500 {
            vr_ws.export_layout_into(&mut vr_str).unwrap();
            WorkspaceLayoutSnapshot::decode_into(&vr_str, &mut vr_snap).unwrap();
            vr_snap.encode_into(&mut vr_str).unwrap();
            acc += vr_snap.panels.len() + vr_str.len();
        }
        acc
    });
    assert_eq!(
        (a6, r6, b6),
        (0, 0, 0),
        "vr_spatial_workspace::persistence allocated {a6}/{r6}/{b6}"
    );

    // 7. health: parts_into reusing Part buffers = 0 allocs
    let h_report = "\
  [OK] CPU thermal: 45 C
  [OK] GPU thermal: 40 C
  [WARN] nvme0 'DiskA_model_name_pad': err_log=2 temp=41C
  [OK] PCIe links clean
  [OK] ACPI verified
  [OK] Network: link UP
";
    let mut h_parts = Vec::new();
    parts_into(h_report, &mut h_parts);
    for p in &mut h_parts {
        p.name.reserve(64);
        p.text.reserve(128);
    }
    let (_, a7, r7, b7) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..1_000 {
            parts_into(h_report, &mut h_parts);
            acc += h_parts.len();
        }
        acc
    });
    assert_eq!((a7, r7, b7), (0, 0, 0), "health allocated {a7}/{r7}/{b7}");

    // 8. elf: parse_into reusing Image::segments = 0 allocs
    let elf_bytes = build_synthetic_elf64(
        true,
        &[(1, 5, 0, 0x40_0000, 128), (1, 6, 256, 0x40_2000, 256)],
    );
    let mut elf_img = Image {
        entry: 0,
        dynamic: false,
        segments: Vec::with_capacity(16),
    };
    let (_, a8, r8, b8) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..2_000 {
            parse_into(&elf_bytes, &mut elf_img).unwrap();
            acc += elf_img.segments.len();
        }
        acc
    });
    assert_eq!((a8, r8, b8), (0, 0, 0), "elf allocated {a8}/{r8}/{b8}");

    // 9. battery: describe_into + json_into = 0 allocs
    let batt = Supply {
        plugged: true,
        battery: Some(Battery {
            percent: 84,
            flow: Flow::Charging,
            minutes: Some(47),
            health_percent: Some(95),
        }),
    };
    let mut b_desc = String::with_capacity(64);
    let mut b_json = String::with_capacity(128);
    let (_, a9, r9, b9) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..2_000 {
            describe_into(batt, &mut b_desc);
            json_into(batt, &mut b_json);
            acc += b_desc.len() + b_json.len();
        }
        acc
    });
    assert_eq!((a9, r9, b9), (0, 0, 0), "battery allocated {a9}/{r9}/{b9}");

    // 10. clock_rate: text_into = 0 allocs
    let mut clk_out = String::with_capacity(192);
    let (_, a10, r10, b10) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..2_000 {
            text_into(
                "crystal",
                First {
                    hz: 3_500_000_000,
                    agree: false,
                },
                3_500_100_000,
                3_500_100_000,
                false,
                &mut clk_out,
            );
            acc += clk_out.len();
        }
        acc
    });
    assert_eq!(
        (a10, r10, b10),
        (0, 0, 0),
        "clock_rate allocated {a10}/{r10}/{b10}"
    );
}

#[test]
fn adversarial_malformed_inputs_never_panic_600_plus() {
    // 1. usb_serial::descriptor (120 probes)
    let mut usb_desc = UsbSerialConfigDescriptor::empty();
    for len in 0..120usize {
        let mut bad = vec![0xFFu8; len];
        if len >= 4 {
            bad[0] = 9;
            bad[1] = 2;
            bad[2..4].copy_from_slice(&(len as u16).to_le_bytes());
        }
        let _ = parse_usb_serial_config_into(0x2341, 0x0043, &bad, &mut usb_desc);
        assert!(usb_desc.ports.is_empty() || parse_usb_serial_config(0x2341, 0x0043, &bad).is_ok());
    }

    // 2. config_backup_policy (100 probes)
    let mut cfg_dec = ConfigBundle::empty();
    for len in 0..100usize {
        let mut raw = vec![0x5Au8; len];
        if len >= 8 {
            raw[..8].copy_from_slice(b"CRNBCK01");
        }
        assert!(ConfigBundle::decode_into(&raw, None, &mut cfg_dec).is_err());
        assert!(cfg_dec.sections.is_empty());
    }

    // 3. vr_spatial_workspace::persistence (100 probes)
    let mut vr_dec = WorkspaceLayoutSnapshot::empty();
    for i in 0..100usize {
        let bad = format!(
            "CRNVRS01\ncrc32=00000000\neye_height=custom:{}\npanel|a|b|NaN|1|2|0|0|0|1|1|0\n",
            if i % 2 == 0 { "0.1" } else { "9.9" }
        );
        let res = WorkspaceLayoutSnapshot::decode_into(&bad, &mut vr_dec);
        assert!(res.is_err());
        assert!(vr_dec.panels.is_empty());
        let _ = decode_layout(&bad[..i.min(bad.len())]);
    }
    assert!(
        encode_layout(
            EyeHeightProfile::Standing,
            &vec![
                SavedPanelLayout {
                    host_key: String::from("h"),
                    panel_key: String::from("p"),
                    pose: SpatialPose {
                        position: SpatialVec3::ZERO,
                        orientation: SpatialQuat::IDENTITY,
                        scale: 1.0,
                        curvature_rad: 0.0,
                    },
                };
                MAX_SAVED_PANELS + 1
            ]
        )
        .is_err()
    );

    // 4. dnd_transfer_policy (100 probes)
    let mut dec_dnd = PersistedDndPolicy::default();
    let mut mime = String::new();
    for i in 0..100usize {
        let hostile = format!("photo_{i}_..\u{202E}/\\foo\x00.png");
        assert!(sanitize_drop_filename_ref(&hostile).is_err());
        assert!(
            verify_payload_header_into("image/png", b"\x7FELF\x02\x01\x01\x00", 512, &mut mime)
                .is_err()
        );
        let raw = format!("CRNDRG01\ncrc32=deadbeef\nPOLICY 1 1 1 1 {i} 1 1\n");
        assert!(decode_policy_into(&raw[..i.min(raw.len())], &mut dec_dnd).is_err());
    }

    // 5. elf (120 probes)
    let mut elf_img = Image::default();
    for i in 0..120usize {
        let mut buf = vec![0xAAu8; i];
        if i >= 16 {
            buf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
            buf[4] = 2;
            buf[5] = 1;
        }
        assert!(parse_into(&buf, &mut elf_img).is_err());
        assert!(elf_img.segments.is_empty());
    }
    let wx_elf = build_synthetic_elf64(false, &[(1, 7, 0, 0x40_0000, 64)]);
    assert!(parse_into(&wx_elf, &mut elf_img).is_err());

    // 6. gpu_fault_recovery + resource_quota + health + battery + clock_rate (100 probes)
    let mut vas_mgr = GpuVasManager::new(GpuVasConfig::default()).unwrap();
    let mut ctrl = GpuFaultController::default();
    let cap = HostCapacity::from_hardware(0, 0);
    let mut arb = ResourceArbiter::new(cap);
    let mut h_out = Vec::new();
    let mut b_out = String::new();
    let mut c_out = String::new();
    for i in 0..100u64 {
        assert!(ctrl.unregister_client(GpuClientId(i + 1)).is_err());
        assert!(
            ctrl.submit(&mut vas_mgr, GpuClientId(i + 1), &[], i, None)
                .is_err()
        );
        let _ = arb.update_resident_in_place(WorkloadId(i + 1), i * 100);
        parts_into(
            &format!("[OK] Unknown sensor {i}\n[WARN] nvme{i} ': temp=-9\n"),
            &mut h_out,
        );
        describe_into(
            Supply {
                plugged: i % 2 == 0,
                battery: None,
            },
            &mut b_out,
        );
        text_into(
            "unknown",
            First {
                hz: i * 1_000_000,
                agree: false,
            },
            i,
            i + 1,
            i % 3 == 0,
            &mut c_out,
        );
    }
}

#[test]
fn paired_abab_release_suite() {
    let iters = if cfg!(debug_assertions) { 50 } else { 2_000 };
    let cases = [
        Supply {
            plugged: true,
            battery: Some(Battery {
                percent: 65,
                flow: Flow::Charging,
                minutes: Some(92),
                health_percent: Some(91),
            }),
        },
        Supply {
            plugged: false,
            battery: Some(Battery {
                percent: 22,
                flow: Flow::Out,
                minutes: Some(140),
                health_percent: Some(89),
            }),
        },
    ];
    let mut b_ms = [0.0f64; 4];
    let mut o_ms = [0.0f64; 4];
    let mut j_out = String::with_capacity(128);
    let mut sink = 0usize;
    for r in 0..4 {
        if r % 2 == 0 {
            let t0 = Instant::now();
            for i in 0..iters {
                sink ^= black_box(json(cases[i & 1]).len());
            }
            b_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            for i in 0..iters {
                json_into(cases[i & 1], &mut j_out);
                sink ^= black_box(j_out.len());
            }
            o_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
        } else {
            let t1 = Instant::now();
            for i in 0..iters {
                json_into(cases[i & 1], &mut j_out);
                sink ^= black_box(j_out.len());
            }
            o_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
            let t0 = Instant::now();
            for i in 0..iters {
                sink ^= black_box(json(cases[i & 1]).len());
            }
            b_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
        }
    }
    black_box(sink);
    b_ms.sort_by(f64::total_cmp);
    o_ms.sort_by(f64::total_cmp);
    println!(
        "BENCH battery::json_into iters={iters}: alloc={:.3} ms -> into={:.3} ms",
        (b_ms[1] + b_ms[2]) * 0.5,
        (o_ms[1] + o_ms[2]) * 0.5,
    );
}
