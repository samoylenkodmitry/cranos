use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::hint::black_box;
use std::alloc::System;

use cranos_runtime::compositor::PixelRect;
use cranos_runtime::guest_acpi::{ACPI_ECAM_BASE, ACPI_ECAM_SIZE, ACPI_SCI_IRQ};
use cranos_runtime::guest_tcp::WIN_AGENT_TCP_PORT;
use cranos_runtime::vmm_guest_profiles::{
    ArmGuestAbi, ArmPageCompatMode, ArmTranslationError, ArmTranslationProfile,
    BinderCapabilityMask, BinderContextId, BinderError, BinderHandle, BinderIpcBroker,
    BinderParcelMeta, BinderServiceId, BinderTxnCode, CranosHwcSurfaceDesc, ELF_MAGIC, ELFCLASS32,
    ELFCLASS64, ELFDATA2LSB, EM_AARCH64, EM_ARM, ET_DYN, ET_EXEC, GuestExecutionMode,
    GuestOsProfile, HwcBlendMode, HwcBufferSlot, HwcBufferSlotId, HwcCompositionType,
    HwcDisplayCompositor, HwcError, HwcLayer, HwcLayerId, HwcRect, HwcTransform,
    LocalExecutionDenied, MAX_BINDER_HANDLES, MAX_BINDER_PARCEL_BYTES,
    MAX_EMBEDDED_HANDLES_PER_PARCEL, MAX_HWC_BUFFER_SLOTS, MAX_HWC_LAYERS,
    MAX_TRANSLATION_CACHE_MIB, NativeBridgeKind, REMOTE_APPLE_TRANSPORT, VmmProfileRegistry,
    WindowsLiveReadiness, WindowsProfileSpec, run_vmm_guest_profiles_selftest,
    write_vmm_profiles_json_into, write_vmm_selftest_json_into,
};
use cranos_runtime::win_agent_proto::{AGENT_PROTO_VERSION, FIRST_PROOF_HOST_CAPS};
use cranos_runtime::windows_container::{CORES_FOR_MORE, DEFAULT_PROCESSORS, MOST_PROCESSORS};

struct CountingAlloc;

std::thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static TRACKED_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static TRACKED_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            let _ = TRACKED_ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
            let _ = TRACKED_ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            let _ = TRACKED_ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
            let _ = TRACKED_ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    TRACKED_ALLOC_CALLS.with(|c| c.set(0));
    TRACKED_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_THIS_THREAD.with(|t| t.set(true));
    let out = f();
    TRACK_THIS_THREAD.with(|t| t.set(false));
    let calls = TRACKED_ALLOC_CALLS.with(Cell::get);
    let bytes = TRACKED_ALLOC_BYTES.with(Cell::get);
    (out, calls, bytes)
}

#[derive(Clone, Copy)]
struct Elf64Spec {
    ei_class: u8,
    ei_data: u8,
    e_type: u16,
    e_machine: u16,
    p_flags: u32,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
    exec_stack: bool,
}

impl Elf64Spec {
    const fn arm64_default() -> Self {
        Self {
            ei_class: ELFCLASS64,
            ei_data: ELFDATA2LSB,
            e_type: ET_DYN,
            e_machine: EM_AARCH64,
            p_flags: 5,
            p_filesz: 4096,
            p_memsz: 8192,
            p_align: 4096,
            exec_stack: false,
        }
    }
}

fn make_elf64(spec: Elf64Spec) -> Vec<u8> {
    let mut buf = vec![0u8; 64 + 56 * 2];
    buf[0..4].copy_from_slice(&ELF_MAGIC);
    buf[4] = spec.ei_class;
    buf[5] = spec.ei_data;
    buf[6] = 1;
    buf[16..18].copy_from_slice(&spec.e_type.to_le_bytes());
    buf[18..20].copy_from_slice(&spec.e_machine.to_le_bytes());
    buf[24..32].copy_from_slice(&0x4000u64.to_le_bytes());
    buf[32..40].copy_from_slice(&64u64.to_le_bytes());
    buf[54..56].copy_from_slice(&56u16.to_le_bytes());
    buf[56..58].copy_from_slice(&2u16.to_le_bytes());

    let p0 = 64;
    buf[p0..p0 + 4].copy_from_slice(&1u32.to_le_bytes());
    buf[p0 + 4..p0 + 8].copy_from_slice(&spec.p_flags.to_le_bytes());
    buf[p0 + 32..p0 + 40].copy_from_slice(&spec.p_filesz.to_le_bytes());
    buf[p0 + 40..p0 + 48].copy_from_slice(&spec.p_memsz.to_le_bytes());
    buf[p0 + 48..p0 + 56].copy_from_slice(&spec.p_align.to_le_bytes());

    let p1 = 64 + 56;
    buf[p1..p1 + 4].copy_from_slice(&0x6474_E551u32.to_le_bytes());
    let stack_flags: u32 = if spec.exec_stack { 3 } else { 2 };
    buf[p1 + 4..p1 + 8].copy_from_slice(&stack_flags.to_le_bytes());
    buf
}

fn make_elf32(
    ei_class: u8,
    e_type: u16,
    e_machine: u16,
    p_flags: u32,
    p_filesz: u32,
    p_memsz: u32,
    p_align: u32,
) -> Vec<u8> {
    let mut buf = vec![0u8; 52 + 32];
    buf[0..4].copy_from_slice(&ELF_MAGIC);
    buf[4] = ei_class;
    buf[5] = ELFDATA2LSB;
    buf[6] = 1;
    buf[16..18].copy_from_slice(&e_type.to_le_bytes());
    buf[18..20].copy_from_slice(&e_machine.to_le_bytes());
    buf[24..28].copy_from_slice(&0x2000u32.to_le_bytes());
    buf[28..32].copy_from_slice(&52u32.to_le_bytes());
    buf[42..44].copy_from_slice(&32u16.to_le_bytes());
    buf[44..46].copy_from_slice(&1u16.to_le_bytes());

    let p0 = 52;
    buf[p0..p0 + 4].copy_from_slice(&1u32.to_le_bytes());
    buf[p0 + 16..p0 + 20].copy_from_slice(&p_filesz.to_le_bytes());
    buf[p0 + 20..p0 + 24].copy_from_slice(&p_memsz.to_le_bytes());
    buf[p0 + 24..p0 + 28].copy_from_slice(&p_flags.to_le_bytes());
    buf[p0 + 28..p0 + 32].copy_from_slice(&p_align.to_le_bytes());
    buf
}

#[test]
fn selftest_passes_end_to_end_with_zero_leaks() {
    let rep = run_vmm_guest_profiles_selftest();
    assert!(rep.passed, "{rep:?}");
    assert!(rep.binder_ops_ok);
    assert!(rep.binder_overflow_denied);
    assert!(rep.binder_cross_context_denied);
    assert!(rep.binder_cap_denied);
    assert_eq!(rep.binder_death_notified, 1);
    assert_eq!(rep.binder_leaked_handles, 0);
    assert_eq!(rep.hwc_layers_composited, 2);
    assert!(rep.hwc_z_order_verified);
    assert!(rep.hwc_protected_preserved);
    assert!(rep.hwc_invalid_geometry_denied);
    assert_eq!(rep.hwc_leaked_slots, 0);
    assert!(rep.arm64_elf_admitted);
    assert!(rep.armv7_elf_admitted);
    assert!(rep.arm_wx_denied);
    assert!(rep.arm_bad_machine_denied);
    assert!(rep.arm_policy_relaxation_denied);
    assert!(rep.windows_profile_parity_ok);
    assert!(rep.windows_ovmf_acpi_apic_pci_live);
    assert!(rep.macos_local_launch_denied);
    assert!(rep.ios_local_launch_denied);
}

#[test]
fn profile_registry_enforces_windows_ovmf_and_remote_apple() {
    assert_eq!(
        GuestOsProfile::parse("linux"),
        Some(GuestOsProfile::LinuxContainer)
    );
    assert_eq!(
        GuestOsProfile::parse("windows_x86_64"),
        Some(GuestOsProfile::WindowsX86_64)
    );
    assert_eq!(
        GuestOsProfile::parse("android_legacy"),
        Some(GuestOsProfile::AndroidLegacy)
    );
    assert_eq!(
        GuestOsProfile::parse("macos"),
        Some(GuestOsProfile::RemoteMacOs)
    );
    assert_eq!(
        GuestOsProfile::parse("ios"),
        Some(GuestOsProfile::RemoteIos)
    );
    assert_eq!(GuestOsProfile::parse("unknown"), None);

    // macOS and iOS must always fail closed regardless of virt or OVMF availability.
    for apple in [GuestOsProfile::RemoteMacOs, GuestOsProfile::RemoteIos] {
        assert_eq!(apple.execution_mode(), GuestExecutionMode::RemoteStreamOnly);
        for virt in [false, true] {
            for ovmf in [false, true] {
                assert_eq!(
                    VmmProfileRegistry::admit_local_launch(apple, virt, ovmf),
                    Err(LocalExecutionDenied::RemoteOnly {
                        profile: apple,
                        recommended_transport: REMOTE_APPLE_TRANSPORT,
                    })
                );
            }
        }
    }

    // Windows x86-64 requires both virt and OVMF and exposes live ACPI/APIC/PCI + win_agent_proto.
    assert_eq!(
        VmmProfileRegistry::admit_local_launch(GuestOsProfile::WindowsX86_64, false, true),
        Err(LocalExecutionDenied::UnsupportedVirtBackend)
    );
    assert_eq!(
        VmmProfileRegistry::admit_local_launch(GuestOsProfile::WindowsX86_64, true, false),
        Err(LocalExecutionDenied::MissingFirmware)
    );
    let win_plan =
        VmmProfileRegistry::admit_local_launch(GuestOsProfile::WindowsX86_64, true, true)
            .expect("Windows x86-64 launch with virt + OVMF must succeed");
    let win = win_plan.windows.expect("Windows spec present");
    assert_eq!(win, WindowsProfileSpec::canonical());
    assert!(win.ovmf_acpi_apic_pci_live);
    assert_eq!(win.acpi_ecam_base, ACPI_ECAM_BASE);
    assert_eq!(win.acpi_ecam_size, ACPI_ECAM_SIZE);
    assert_eq!(win.acpi_sci_irq, ACPI_SCI_IRQ);
    assert_eq!(win.agent_proto_version, AGENT_PROTO_VERSION);
    assert_eq!(win.agent_tcp_port, WIN_AGENT_TCP_PORT);
    assert_eq!(win.agent_host_caps, FIRST_PROOF_HOST_CAPS);
    assert!(!win.host_file_grants_enabled);
    assert_eq!(win.default_vcpus, DEFAULT_PROCESSORS);
    assert_eq!(win.max_vcpus, MOST_PROCESSORS);
    assert_eq!(win.min_host_cores_for_smp, CORES_FOR_MORE);

    // Android legacy launches with ARM translation policy attached.
    let android_plan =
        VmmProfileRegistry::admit_local_launch(GuestOsProfile::AndroidLegacy, true, false)
            .expect("Android legacy launch without OVMF must succeed");
    assert!(android_plan.spec.android_shims_enabled);
    let arm = android_plan.arm_translation.expect("ARM policy present");
    assert_eq!(arm, ArmTranslationProfile::default_android_legacy());
}

#[test]
fn binder_ipc_isolation_caps_limits_and_churn_zero_leaks() {
    let mut broker = BinderIpcBroker::new();
    let sys = BinderContextId(10);
    let app_a = BinderContextId(20);
    let app_b = BinderContextId(30);

    assert_eq!(
        broker.open_context(BinderContextId(0), BinderCapabilityMask::ALL),
        Err(BinderError::UnknownContext)
    );
    broker.open_context(sys, BinderCapabilityMask::ALL).unwrap();
    assert_eq!(
        broker.open_context(sys, BinderCapabilityMask::ALL),
        Err(BinderError::DuplicateContext)
    );
    broker
        .open_context(
            app_a,
            BinderCapabilityMask::SURFACE_FLINGER.union(BinderCapabilityMask::AUDIO_FLINGER),
        )
        .unwrap();
    broker
        .open_context(app_b, BinderCapabilityMask::ACTIVITY_MANAGER)
        .unwrap();

    for svc in [
        BinderServiceId::SurfaceFlinger,
        BinderServiceId::ActivityManager,
        BinderServiceId::AudioFlinger,
        BinderServiceId::InputFlinger,
    ] {
        assert!(!svc.as_str().is_empty());
        broker.register_service(sys, svc).unwrap();
    }
    assert_eq!(
        broker.register_service(sys, BinderServiceId::SurfaceFlinger),
        Err(BinderError::ServiceAlreadyRegistered)
    );
    assert_eq!(
        broker.register_service(app_b, BinderServiceId::SurfaceFlinger),
        Err(BinderError::CapabilityDenied)
    );

    let h_sf = broker
        .lookup_service(app_a, BinderServiceId::SurfaceFlinger)
        .unwrap();
    let h_aud = broker
        .lookup_service(app_a, BinderServiceId::AudioFlinger)
        .unwrap();
    let h_am = broker
        .lookup_service(app_b, BinderServiceId::ActivityManager)
        .unwrap();

    // Exact parcel boundary: MAX_BINDER_PARCEL_BYTES allowed, +1 denied.
    let ok_rx = broker
        .transact(
            app_a,
            h_sf,
            BinderTxnCode(7),
            &BinderParcelMeta::plain(MAX_BINDER_PARCEL_BYTES, MAX_BINDER_PARCEL_BYTES),
        )
        .unwrap();
    assert_eq!(ok_rx.service, BinderServiceId::SurfaceFlinger);
    assert_eq!(
        broker.transact(
            app_a,
            h_sf,
            BinderTxnCode(7),
            &BinderParcelMeta::plain(MAX_BINDER_PARCEL_BYTES + 1, 64),
        ),
        Err(BinderError::ParcelTooLarge)
    );
    assert_eq!(
        broker.transact(
            app_a,
            h_sf,
            BinderTxnCode(7),
            &BinderParcelMeta::plain(64, MAX_BINDER_PARCEL_BYTES + 1),
        ),
        Err(BinderError::ParcelTooLarge)
    );

    // Embedded handle ownership smuggling check: app_a cannot smuggle app_b's handle!
    let mut parcel = BinderParcelMeta::plain(128, 128);
    parcel.embedded_handle_count = 1;
    parcel.embedded_handles[0] = h_aud;
    assert!(
        broker
            .transact(app_a, h_sf, BinderTxnCode(8), &parcel)
            .is_ok()
    );

    parcel.embedded_handles[0] = h_am;
    assert_eq!(
        broker.transact(app_a, h_sf, BinderTxnCode(9), &parcel),
        Err(BinderError::CrossContextHandleDenied)
    );

    parcel.embedded_handle_count = MAX_EMBEDDED_HANDLES_PER_PARCEL + 1;
    assert_eq!(
        broker.transact(app_a, h_sf, BinderTxnCode(10), &parcel),
        Err(BinderError::TooManyEmbeddedHandles)
    );

    // Cross-context acquire/release/link denied.
    assert_eq!(
        broker.acquire_handle(app_b, h_sf),
        Err(BinderError::CrossContextHandleDenied)
    );
    assert_eq!(
        broker.release_handle(app_b, h_sf),
        Err(BinderError::CrossContextHandleDenied)
    );
    assert_eq!(
        broker.link_to_death(app_b, h_sf, 42),
        Err(BinderError::CrossContextHandleDenied)
    );

    // Refcount acquire/release lifecycle + stale handle generation rejection.
    assert_eq!(broker.acquire_handle(app_a, h_aud), Ok(2));
    assert_eq!(broker.release_handle(app_a, h_aud), Ok(1));
    assert_eq!(broker.release_handle(app_a, h_aud), Ok(0));
    assert_eq!(
        broker.transact(
            app_a,
            h_aud,
            BinderTxnCode(11),
            &BinderParcelMeta::plain(8, 8)
        ),
        Err(BinderError::StaleOrInvalidHandle)
    );

    // Death recipient notification when service owner crashes/tears down.
    broker.link_to_death(app_a, h_sf, 0xCAFE_0001).unwrap();
    broker.link_to_death(app_b, h_am, 0xCAFE_0002).unwrap();
    let td_sys = broker.teardown_context(sys);
    assert_eq!(td_sys.services_unregistered, 4);
    assert_eq!(td_sys.death_recipients_notified, 2);
    assert_eq!(
        broker.last_notified_death_cookies(),
        &[0xCAFE_0001, 0xCAFE_0002]
    );

    // Stale handles after service teardown fail with DeadObject.
    assert_eq!(
        broker.transact(
            app_a,
            h_sf,
            BinderTxnCode(12),
            &BinderParcelMeta::plain(8, 8)
        ),
        Err(BinderError::DeadObject)
    );

    let td_a = broker.teardown_context(app_a);
    let td_b = broker.teardown_context(app_b);
    assert_eq!(td_a.handles_released, 1);
    assert_eq!(td_b.handles_released, 1);
    assert_eq!(broker.live_handles_for_context(app_a), 0);
    assert_eq!(broker.total_live_handles(), 0);
    assert_eq!(broker.total_live_services(), 0);
    assert_eq!(broker.total_death_recipients(), 0);

    // Handle table cap and 100-cycle churn test proving zero leaks.
    for cycle in 0..100u32 {
        let s_ctx = BinderContextId(100 + cycle);
        let c_ctx = BinderContextId(500 + cycle);
        broker
            .open_context(s_ctx, BinderCapabilityMask::ALL)
            .unwrap();
        broker
            .open_context(c_ctx, BinderCapabilityMask::ALL)
            .unwrap();
        broker
            .register_service(s_ctx, BinderServiceId::SurfaceFlinger)
            .unwrap();
        if cycle == 0 {
            for _ in 0..MAX_BINDER_HANDLES {
                broker
                    .lookup_service(c_ctx, BinderServiceId::SurfaceFlinger)
                    .unwrap();
            }
            assert_eq!(
                broker.lookup_service(c_ctx, BinderServiceId::SurfaceFlinger),
                Err(BinderError::HandleTableFull)
            );
        } else {
            let h = broker
                .lookup_service(c_ctx, BinderServiceId::SurfaceFlinger)
                .unwrap();
            broker.link_to_death(c_ctx, h, u64::from(cycle)).unwrap();
        }
        broker.teardown_context(s_ctx);
        broker.teardown_context(c_ctx);
        assert_eq!(broker.total_live_handles(), 0);
        assert_eq!(broker.total_live_services(), 0);
        assert_eq!(broker.total_death_recipients(), 0);
    }
}

#[test]
fn hwc_compositor_z_order_protected_bounds_and_teardown() {
    assert_eq!(
        HwcDisplayCompositor::new(0, 1080).err(),
        Some(HwcError::InvalidDisplayDimensions)
    );
    assert_eq!(
        HwcDisplayCompositor::new(8192, 4320).err(),
        Some(HwcError::InvalidDisplayDimensions)
    );

    let mut hwc = HwcDisplayCompositor::new(1920, 1080).unwrap();
    assert_eq!(
        hwc.register_buffer_slot(
            HwcBufferSlotId(MAX_HWC_BUFFER_SLOTS as u16),
            HwcBufferSlot {
                buffer_id: 1,
                width: 64,
                height: 64,
                stride_bytes: 256,
                protected: false,
            },
        ),
        Err(HwcError::SlotOutOfRange)
    );
    assert_eq!(
        hwc.register_buffer_slot(
            HwcBufferSlotId(0),
            HwcBufferSlot {
                buffer_id: 1,
                width: 64,
                height: 64,
                stride_bytes: 128,
                protected: false,
            },
        ),
        Err(HwcError::InvalidBufferSpec)
    );

    hwc.register_buffer_slot(
        HwcBufferSlotId(0),
        HwcBufferSlot {
            buffer_id: 1001,
            width: 1920,
            height: 1080,
            stride_bytes: 1920 * 4,
            protected: false,
        },
    )
    .unwrap();
    hwc.register_buffer_slot(
        HwcBufferSlotId(1),
        HwcBufferSlot {
            buffer_id: 2002,
            width: 800,
            height: 600,
            stride_bytes: 800 * 4,
            protected: true,
        },
    )
    .unwrap();

    let layers = [
        HwcLayer {
            layer_id: HwcLayerId(9),
            buffer_slot: HwcBufferSlotId(1),
            z_order: 5,
            display_frame: HwcRect::new(-100, 50, 700, 650),
            source_crop: PixelRect::new(0, 0, 800, 600),
            damage_rect: Some(PixelRect::new(0, 50, 700, 600)),
            blend_mode: HwcBlendMode::Premultiplied,
            transform: HwcTransform::Rot90,
            composition: HwcCompositionType::Device,
            plane_alpha: 240,
            acquire_fence: 33,
            protected: true,
        },
        HwcLayer {
            layer_id: HwcLayerId(3),
            buffer_slot: HwcBufferSlotId(0),
            z_order: -4,
            display_frame: HwcRect::new(0, 0, 1920, 1080),
            source_crop: PixelRect::new(0, 0, 1920, 1080),
            damage_rect: None,
            blend_mode: HwcBlendMode::None,
            transform: HwcTransform::Identity,
            composition: HwcCompositionType::Device,
            plane_alpha: 255,
            acquire_fence: 11,
            protected: false,
        },
        HwcLayer {
            layer_id: HwcLayerId(5),
            buffer_slot: HwcBufferSlotId(99),
            z_order: -4,
            display_frame: HwcRect::new(10, 10, 110, 60),
            source_crop: PixelRect::default(),
            damage_rect: None,
            blend_mode: HwcBlendMode::Coverage,
            transform: HwcTransform::Identity,
            composition: HwcCompositionType::SolidColor,
            plane_alpha: 128,
            acquire_fence: 0,
            protected: false,
        },
    ];
    let mut out = [CranosHwcSurfaceDesc::default(); MAX_HWC_LAYERS];
    let plan = hwc.present_frame(&layers, &mut out).unwrap();
    assert_eq!(plan.layer_count, 3);
    assert!(plan.any_protected);
    assert_eq!(out[0].layer_id, HwcLayerId(3));
    assert!(out[0].opaque);
    assert_eq!(out[1].layer_id, HwcLayerId(5));
    assert_eq!(out[1].buffer_id, 0);
    assert_eq!(out[2].layer_id, HwcLayerId(9));
    assert!(out[2].protected);
    assert_eq!(out[2].quad.dst_x, 0);
    assert_eq!(out[2].quad.dst_w, 700);
    assert_eq!(plan.damage_union, PixelRect::new(0, 0, 1920, 1080));

    // Reject duplicate layer ID, zero layer ID, out-of-bounds crop, offscreen rect, and > MAX_HWC_LAYERS.
    assert_eq!(
        hwc.present_frame(&[], &mut out),
        Err(HwcError::InvalidLayerCount)
    );
    let dup = [layers[0], layers[0]];
    assert_eq!(
        hwc.present_frame(&dup, &mut out),
        Err(HwcError::DuplicateOrZeroLayerId)
    );
    let mut bad_crop = layers[1];
    bad_crop.source_crop = PixelRect::new(1900, 0, 100, 100);
    assert_eq!(
        hwc.present_frame(&[bad_crop], &mut out),
        Err(HwcError::SourceCropOutOfBounds)
    );
    let mut offscreen = layers[1];
    offscreen.display_frame = HwcRect::new(2000, 0, 2400, 400);
    assert_eq!(
        hwc.present_frame(&[offscreen], &mut out),
        Err(HwcError::OutOfDisplayBounds)
    );
    let mut overflow_rect = layers[1];
    overflow_rect.display_frame = HwcRect::new(i32::MIN, 0, i32::MAX, 100);
    assert_eq!(
        hwc.present_frame(&[overflow_rect], &mut out),
        Err(HwcError::InvalidGeometry)
    );
    let mut downgrade = layers[0];
    downgrade.protected = false;
    assert_eq!(
        hwc.present_frame(&[downgrade], &mut out),
        Err(HwcError::ProtectedFlagMismatch)
    );

    assert_eq!(hwc.release_guest_slots(), 2);
    assert_eq!(hwc.active_buffer_slots(), 0);
}

#[test]
fn arm_translation_validates_arm64_armv7_and_rejects_malicious_inputs() {
    let policy = ArmTranslationProfile::default_android_legacy();
    assert!(policy.validate_policy().is_ok());

    let arm64_16k = make_elf64(Elf64Spec {
        p_align: 16_384,
        ..Elf64Spec::arm64_default()
    });
    let v64 = policy.validate_arm_elf(&arm64_16k).unwrap();
    assert_eq!(v64.abi, ArmGuestAbi::Arm64V8a);
    assert!(v64.requires_16k_compat);
    assert_eq!(v64.bridge_property, "libndk_translation.so");

    let mut strict_4k = policy;
    strict_4k.page_compat = ArmPageCompatMode::Native4KiB;
    assert_eq!(
        strict_4k.validate_arm_elf(&arm64_16k),
        Err(ArmTranslationError::AlignmentViolation)
    );

    let armv7_4k = make_elf32(ELFCLASS32, ET_EXEC, EM_ARM, 5, 4096, 4096, 4096);
    let mut houdini = policy;
    houdini.bridge = NativeBridgeKind::HoudiniCompat;
    let v32 = houdini.validate_arm_elf(&armv7_4k).unwrap();
    assert_eq!(v32.abi, ArmGuestAbi::ArmeabiV7a);
    assert_eq!(v32.bridge_property, "libhoudini.so");
    assert_eq!(v32.binfmt_interpreter, "/system/bin/houdini");

    // W+X PT_LOAD and executable PT_GNU_STACK must fail closed.
    let wx64 = make_elf64(Elf64Spec {
        p_flags: 7,
        p_memsz: 4096,
        ..Elf64Spec::arm64_default()
    });
    assert_eq!(
        policy.validate_arm_elf(&wx64),
        Err(ArmTranslationError::WxSegmentViolation)
    );
    let exec_stack = make_elf64(Elf64Spec {
        p_memsz: 4096,
        exec_stack: true,
        ..Elf64Spec::arm64_default()
    });
    assert_eq!(
        policy.validate_arm_elf(&exec_stack),
        Err(ArmTranslationError::WxSegmentViolation)
    );

    // Mismatched class/machine, big-endian, x86_64, filesz > memsz, bad magic, truncated.
    let bad_class = make_elf64(Elf64Spec {
        ei_class: ELFCLASS32,
        p_memsz: 4096,
        ..Elf64Spec::arm64_default()
    });
    assert_eq!(
        policy.validate_arm_elf(&bad_class),
        Err(ArmTranslationError::AbiClassMismatch)
    );
    let big_endian = make_elf64(Elf64Spec {
        ei_data: 2,
        p_memsz: 4096,
        ..Elf64Spec::arm64_default()
    });
    assert_eq!(
        policy.validate_arm_elf(&big_endian),
        Err(ArmTranslationError::NonLittleEndian)
    );
    let x86 = make_elf64(Elf64Spec {
        e_machine: 62,
        p_memsz: 4096,
        ..Elf64Spec::arm64_default()
    });
    assert_eq!(
        policy.validate_arm_elf(&x86),
        Err(ArmTranslationError::UnsupportedMachine(62))
    );
    let filesz_gt_memsz = make_elf64(Elf64Spec {
        p_filesz: 8192,
        p_memsz: 4096,
        ..Elf64Spec::arm64_default()
    });
    assert_eq!(
        policy.validate_arm_elf(&filesz_gt_memsz),
        Err(ArmTranslationError::InvalidProgramHeaders)
    );
    assert_eq!(
        policy.validate_arm_elf(&[0u8; 32]),
        Err(ArmTranslationError::TruncatedHeader)
    );

    // Policy relaxations & oversized translation cache fail closed.
    let mut bad_pol = policy;
    bad_pol.forbid_ring0_relaxation = false;
    assert_eq!(
        bad_pol.validate_arm_elf(&arm64_16k),
        Err(ArmTranslationError::PolicyRelaxationDenied)
    );
    let mut huge_cache = policy;
    huge_cache.translation_cache_mib = MAX_TRANSLATION_CACHE_MIB + 1;
    assert_eq!(
        huge_cache.validate_arm_elf(&arm64_16k),
        Err(ArmTranslationError::TranslationCacheQuotaExceeded)
    );
}

#[test]
fn hot_paths_zero_alloc_and_600_adversarial_probes() {
    // Canary: verify CountingAlloc genuinely observes heap allocations.
    let (_, canary_calls, canary_bytes) = measure_allocs(|| {
        let bx = Box::new([0xA5u8; 64]);
        let bx = black_box(bx);
        bx[0]
    });
    assert!(canary_calls >= 1 && canary_bytes >= 64, "canary inactive");

    // 1. Steady-state Binder transact zero-alloc proof across 5,000 calls.
    let mut broker = BinderIpcBroker::new();
    let s = BinderContextId(1);
    let c = BinderContextId(2);
    broker.open_context(s, BinderCapabilityMask::ALL).unwrap();
    broker.open_context(c, BinderCapabilityMask::ALL).unwrap();
    broker
        .register_service(s, BinderServiceId::SurfaceFlinger)
        .unwrap();
    let h = broker
        .lookup_service(c, BinderServiceId::SurfaceFlinger)
        .unwrap();
    let parcel = BinderParcelMeta::plain(4096, 1024);
    let (tx_count, calls, bytes) = measure_allocs(|| {
        let mut ok = 0u64;
        for i in 0..5_000u32 {
            let rx = broker.transact(c, h, BinderTxnCode(i), &parcel).unwrap();
            ok += rx.txn_seq;
        }
        black_box(ok)
    });
    assert!(tx_count > 0);
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "Binder transact must allocate 0 bytes"
    );

    // 2. Steady-state HWC present_frame zero-alloc proof across 5,000 frames.
    let mut hwc = HwcDisplayCompositor::new(1920, 1080).unwrap();
    hwc.register_buffer_slot(
        HwcBufferSlotId(0),
        HwcBufferSlot {
            buffer_id: 77,
            width: 1920,
            height: 1080,
            stride_bytes: 1920 * 4,
            protected: false,
        },
    )
    .unwrap();
    let layers = [HwcLayer {
        layer_id: HwcLayerId(1),
        buffer_slot: HwcBufferSlotId(0),
        z_order: 0,
        display_frame: HwcRect::new(0, 0, 1920, 1080),
        source_crop: PixelRect::new(0, 0, 1920, 1080),
        damage_rect: None,
        blend_mode: HwcBlendMode::None,
        transform: HwcTransform::Identity,
        composition: HwcCompositionType::Device,
        plane_alpha: 255,
        acquire_fence: 1,
        protected: false,
    }];
    let mut lowered = [CranosHwcSurfaceDesc::default(); MAX_HWC_LAYERS];
    let (frames, calls, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..5_000 {
            let plan = hwc.present_frame(&layers, &mut lowered).unwrap();
            acc += plan.frame_seq;
        }
        black_box(acc)
    });
    assert!(frames > 0);
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "HWC present_frame must allocate 0 bytes"
    );

    // 3. Steady-state ARM ELF validation zero-alloc proof across 5,000 calls.
    let policy = ArmTranslationProfile::default_android_legacy();
    let arm64 = make_elf64(Elf64Spec::arm64_default());
    let (admitted, calls, bytes) = measure_allocs(|| {
        let mut n = 0usize;
        for _ in 0..5_000 {
            if policy.validate_arm_elf(&arm64).is_ok() {
                n += 1;
            }
        }
        black_box(n)
    });
    assert_eq!(admitted, 5_000);
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "ARM ELF validator must allocate 0 bytes"
    );

    // 4. 600+ adversarial fail-closed probes across Binder, HWC, ARM ELF, and Remote Apple.
    let mut denials = 0usize;
    // 200 forged Binder handles & oversized parcels.
    for i in 0..200u32 {
        let fake_handle = BinderHandle((i << 16) | ((i % 90) + 1));
        if broker
            .transact(
                BinderContextId(999),
                fake_handle,
                BinderTxnCode(i),
                &BinderParcelMeta::plain(MAX_BINDER_PARCEL_BYTES + (i as usize) + 1, 64),
            )
            .is_err()
        {
            denials += 1;
        }
    }
    // 200 malformed HWC frames (inverted rects, overflow coords, unknown slots).
    for i in 0..200i32 {
        let bad = HwcLayer {
            layer_id: HwcLayerId((i as u32) + 1),
            buffer_slot: HwcBufferSlotId(if i % 2 == 0 { 0 } else { 55 }),
            z_order: i,
            display_frame: HwcRect::new(500 + i, 500, 400 - i, 400),
            source_crop: PixelRect::new(0, 0, 100, 100),
            damage_rect: None,
            blend_mode: HwcBlendMode::None,
            transform: HwcTransform::Identity,
            composition: HwcCompositionType::Device,
            plane_alpha: 255,
            acquire_fence: 0,
            protected: false,
        };
        if hwc.present_frame(&[bad], &mut lowered).is_err() {
            denials += 1;
        }
    }
    // 200 mutated/hostile ARM ELF headers (corrupted magic, non-ARM machines, W+X, overflow phoff).
    for i in 0..200u16 {
        let mut hostile = arm64.clone();
        match i % 4 {
            0 => hostile[0] ^= 0xFF,
            1 => hostile[18..20].copy_from_slice(&(i + 200).to_le_bytes()),
            2 => hostile[68..72].copy_from_slice(&7u32.to_le_bytes()),
            _ => hostile[32..40].copy_from_slice(&u64::MAX.to_le_bytes()),
        }
        if policy.validate_arm_elf(&hostile).is_err() {
            denials += 1;
        }
    }
    // 20 remote-only Apple local-launch attempts.
    for i in 0..20usize {
        let target = if i % 2 == 0 {
            GuestOsProfile::RemoteMacOs
        } else {
            GuestOsProfile::RemoteIos
        };
        if matches!(
            VmmProfileRegistry::admit_local_launch(target, true, true),
            Err(LocalExecutionDenied::RemoteOnly { .. })
        ) {
            denials += 1;
        }
    }
    assert_eq!(denials, 620);

    // 5. Verify zero-format JSON emitters produce valid parseable JSON.
    let live = WindowsLiveReadiness {
        hardware_virt_backend: "amd_svm",
        ovmf_firmware_present: true,
        ovmf_firmware_path: Some("vol0:/OVMF.fd"),
        stored_snapshot_present: false,
        uefi_running: false,
        agent_mode_enabled: false,
    };
    let mut profiles_json = String::new();
    write_vmm_profiles_json_into(&mut profiles_json, &live, 1, Some(true));
    assert!(profiles_json.contains("\"id\":\"windows_x86_64\""));
    assert!(profiles_json.contains("\"id\":\"android_legacy\""));
    assert!(profiles_json.contains("\"id\":\"macos\",\"execution_mode\":\"remote_stream_only\",\"remote_only\":true,\"local_launch_allowed\":false"));
    assert!(profiles_json.contains("\"id\":\"ios\",\"execution_mode\":\"remote_stream_only\",\"remote_only\":true,\"local_launch_allowed\":false"));

    let rep = run_vmm_guest_profiles_selftest();
    let mut selftest_json = String::new();
    write_vmm_selftest_json_into(&mut selftest_json, &rep, &live, 1, 0, 0);
    assert!(selftest_json.contains("\"passed\":true"));
    assert!(selftest_json.contains("\"binder_leaked_handles\":0"));
    assert!(selftest_json.contains("\"hwc_leaked_slots\":0"));
}
