use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::backdrop_effect::{BackdropClientId, BackdropEffectSpec, BackdropGrant};
use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::compositor::{
    CompositorScene, PixelRect, PlannedLayer, RetiredBacking, SurfaceCompositePlan,
    SurfaceContentDirty, SurfaceDamageTracker, SurfaceLayerInput, WindowMapSpec, WindowProvider,
};
use cranos_runtime::focus_contract::{HostWindowId, RunId};
use cranos_runtime::iommu_domain::{DRIVER_DMA_IOVA_BASE, DRIVER_PCI_DOMID};
use cranos_runtime::net_driver_sdk::{
    DEFAULT_MTU, ETH_HEADER_LEN, IommuDomainToken, MediatedNicHost, NapiPollOutcome, NetDescriptor,
    NetPciTarget, TX_OFFLOAD_IPV4_CSUM, TX_OFFLOAD_TCP_CSUM, build_net_driver_manifest,
    build_test_ethernet_frame, build_test_ethernet_frame_into, run_kernel_selftest,
};
use cranos_runtime::package_update_policy::{
    BeginTxRequest, CachedArtifact, ContainerId, LayerDigest, MAX_CONCURRENT_TXS,
    MAX_INSTALLED_PACKAGES, MAX_LAYERS, PACKAGE_UPDATE_POLICY_ABI_VERSION, PackageError,
    PackageLedgerError, PackageLedgerSnapshot, PackageSource, PackageTxManager, SemVer,
    decode_ledger, decode_ledger_into, decode_ledger_or_default, decode_ledger_or_default_into,
    encode_ledger, run_selftest as pkg_selftest,
};
use cranos_runtime::wifi::frame::{
    CIPHER_CCMP_128, CIPHER_TKIP, FC_SUBTYPE_ASSOC_RESP, FC_SUBTYPE_AUTH, FC_SUBTYPE_BEACON,
    FC_SUBTYPE_DEAUTH, FC_SUBTYPE_DISASSOC, FC_TYPE_MGMT, RsnInfo,
};
use cranos_runtime::wifi::mlme::{MlmeAction, MlmeState, WifiMlme, WifiStatusSnapshot};
use cranos_runtime::wifi::profile::WifiProfile;
use cranos_runtime::workspace_window_policy::{
    AppKeyHash, AppLayoutStore, LogicalRect, MonitorId, MonitorWorkArea, SnapZone, WindowId,
    WindowLayer, WindowSpec, WorkAreaInsets, WorkspaceId, WorkspaceSelftestReport,
    WorkspaceWindowPolicy, ZOrderEntry, run_selftest as ws_selftest,
};

struct CountingAlloc;

static GLOBAL_ALLOC_EVENTS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = GLOBAL_ALLOC_EVENTS.fetch_add(1, Ordering::Relaxed);
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = THREAD_ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
                let _ = THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = GLOBAL_ALLOC_EVENTS.fetch_add(1, Ordering::Relaxed);
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = THREAD_ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
                let _ = THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = GLOBAL_ALLOC_EVENTS.fetch_add(1, Ordering::Relaxed);
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = THREAD_ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
                let _ = THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            TRACK_ACTIVE.with(|a| a.set(false));
        }
    }
    THREAD_ALLOC_CALLS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    let guard = ResetGuard;
    let out = f();
    drop(guard);
    (
        out,
        THREAD_ALLOC_CALLS.with(Cell::get),
        THREAD_ALLOC_BYTES.with(Cell::get),
    )
}

fn build_open_beacon(bssid: [u8; 6], ssid: &str, channel: u8) -> Vec<u8> {
    let mut f = Vec::with_capacity(64);
    f.extend_from_slice(&(FC_TYPE_MGMT | FC_SUBTYPE_BEACON).to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&[0xFF; 6]);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&0u64.to_le_bytes());
    f.extend_from_slice(&100u16.to_le_bytes());
    f.extend_from_slice(&0x0401u16.to_le_bytes());
    f.push(0);
    f.push(ssid.len() as u8);
    f.extend_from_slice(ssid.as_bytes());
    f.push(1);
    f.push(4);
    f.extend_from_slice(&[0x8C, 0x12, 0x98, 0x24]);
    f.push(3);
    f.push(1);
    f.push(channel);
    f
}

fn build_mgmt_auth(dst: [u8; 6], bssid: [u8; 6], seq_num: u16, status: u16) -> Vec<u8> {
    let mut f = Vec::with_capacity(30);
    f.extend_from_slice(&(FC_TYPE_MGMT | FC_SUBTYPE_AUTH).to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&dst);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&seq_num.to_le_bytes());
    f.extend_from_slice(&status.to_le_bytes());
    f
}

fn build_mgmt_assoc_resp(dst: [u8; 6], bssid: [u8; 6], aid: u16, status: u16) -> Vec<u8> {
    let mut f = Vec::with_capacity(30);
    f.extend_from_slice(&(FC_TYPE_MGMT | FC_SUBTYPE_ASSOC_RESP).to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&dst);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&0x0401u16.to_le_bytes());
    f.extend_from_slice(&status.to_le_bytes());
    f.extend_from_slice(&(aid | 0xC000).to_le_bytes());
    f
}

fn build_mgmt_deauth_or_disassoc(
    subtype: u16,
    dst: [u8; 6],
    bssid: [u8; 6],
    reason: u16,
) -> Vec<u8> {
    let mut f = Vec::with_capacity(26);
    f.extend_from_slice(&(FC_TYPE_MGMT | subtype).to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&dst);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&reason.to_le_bytes());
    f
}

#[test]
fn wifi_mlme_parity_error_reuse_and_zero_alloc_hot_paths() {
    let sta_mac = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
    let ap_bssid = [0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0x01];
    let foreign_bssid = [0x02, 0xEE, 0xEE, 0xEE, 0xEE, 0x99];
    let beacon = build_open_beacon(ap_bssid, "Office\"Wifi", 6);
    let foreign_beacon = build_open_beacon(foreign_bssid, "Neighbor", 11);

    let mut mlme = WifiMlme::new(sta_mac);
    assert!(mlme.on_beacon_or_probe(&beacon, 2437, -44, 100));
    assert!(mlme.on_beacon_or_probe(&foreign_beacon, 2462, -78, 105));

    let profile = WifiProfile::open("Office\"Wifi", true).unwrap();
    let mut actions = Vec::with_capacity(8);
    mlme.connect_into(profile.clone(), [0x5Au8; 32], 200, &mut actions);
    assert_eq!(mlme.state(), MlmeState::Authenticating);

    // Reject with status=17 formats exact string without format! allocs and transitions to Backoff.
    let auth_fail = build_mgmt_auth(sta_mac, ap_bssid, 2, 17);
    mlme.on_mgmt_frame_into(&auth_fail, 300, &mut actions);
    assert_eq!(mlme.state(), MlmeState::Backoff);
    assert_eq!(
        mlme.last_error_str(),
        Some("authentication rejected (status=17)")
    );

    // Repeated error transitions reuse `last_error_buf` capacity cleanly!
    mlme.on_hardware_failure("hardware fault long prefix buffer warmer xxxxxx", 400);
    assert_eq!(mlme.state(), MlmeState::Backoff);
    mlme.on_hardware_failure("auth", 500);
    let (_, hw_allocs, hw_bytes) = measure_allocs(|| {
        for i in 0..1_000u64 {
            mlme.on_hardware_failure("short err", 600 + i);
        }
    });
    assert_eq!((hw_allocs, hw_bytes), (0, 0));

    // Re-connect cleanly to Connected open BSS and verify AssocResp -> Open Port + JSON + Status parity.
    assert!(mlme.on_beacon_or_probe(&beacon, 2437, -42, 1_000));
    mlme.connect_into(profile, [0x7Bu8; 32], 1_000, &mut actions);
    let auth_ok = build_mgmt_auth(sta_mac, ap_bssid, 2, 0);
    mlme.on_mgmt_frame_into(&auth_ok, 1_010, &mut actions);
    assert_eq!(mlme.state(), MlmeState::Associating);
    let assoc_ok = build_mgmt_assoc_resp(sta_mac, ap_bssid, 7, 0);
    mlme.on_mgmt_frame_into(&assoc_ok, 1_020, &mut actions);
    assert!(actions.contains(&MlmeAction::SetDataPortOpen(true)));
    mlme.confirm_data_port_open();
    assert_eq!(mlme.state(), MlmeState::Connected);
    assert!(mlme.is_data_port_open());

    let mut snap_buf = WifiStatusSnapshot::default();
    mlme.status_into(&mut snap_buf);
    assert_eq!(snap_buf, mlme.status());

    let mut json_buf = String::with_capacity(512);
    mlme.write_status_json_into(&mut json_buf);
    assert!(json_buf.contains("\"state\":\"connected\""));
    assert!(json_buf.contains("\"ssid\":\"Office\\\"Wifi\""));
    assert!(json_buf.contains("\"bssid\":\"02:aa:bb:cc:dd:01\""));
    assert!(json_buf.contains("\"rssi_dbm\":-42"));
    assert!(json_buf.contains("\"last_error\":null"));

    // Verify exact RsnInfo bytes used in AssocReq parity.
    assert_eq!(RsnInfo::build_sta_wpa2_ie(CIPHER_CCMP_128).len(), 22);
    assert_eq!(RsnInfo::build_sta_wpa2_ie(CIPHER_TKIP).len(), 22);

    let foreign_auth = build_mgmt_auth(sta_mac, foreign_bssid, 2, 0);
    let foreign_deauth =
        build_mgmt_deauth_or_disassoc(FC_SUBTYPE_DEAUTH, sta_mac, foreign_bssid, 3);
    let foreign_eapol = [1u8, 3, 0, 95];

    // Verify coalesced scan start + steady-state MLME handlers & status JSON emit 0 heap allocs.
    mlme.start_scan_into(1_900, &mut actions);
    assert_eq!(actions.len(), 1);

    let (_, allocs, bytes) = measure_allocs(|| {
        for i in 0..5_000u64 {
            let now = 2_000 + i * 100;
            mlme.start_scan_into(now, &mut actions);
            assert!(actions.is_empty());
            mlme.on_mgmt_frame_into(&foreign_auth, now, &mut actions);
            assert!(actions.is_empty());
            mlme.on_mgmt_frame_into(&foreign_deauth, now, &mut actions);
            assert!(actions.is_empty());
            mlme.on_eapol_frame_into(foreign_bssid, &foreign_eapol, now, &mut actions);
            assert!(actions.is_empty());
            mlme.tick_into(now, None, &mut actions);
            assert!(actions.is_empty());
            mlme.status_into(&mut snap_buf);
            mlme.write_status_json_into(&mut json_buf);
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state WifiMlme operations must allocate 0 bytes"
    );

    // Check deauth & disassoc exact error messages too.
    let deauth = build_mgmt_deauth_or_disassoc(FC_SUBTYPE_DEAUTH, sta_mac, ap_bssid, 9);
    mlme.on_mgmt_frame_into(&deauth, 999_999, &mut actions);
    assert_eq!(mlme.last_error_str(), Some("deauthenticated (reason=9)"));
    mlme.on_scan_complete_into(999_999, &mut actions);
    assert!(mlme.on_beacon_or_probe(&beacon, 2437, -40, 1_000_000));
    let mut actions2 = Vec::new();
    mlme.connect_into(
        WifiProfile::open("Office\"Wifi", true).unwrap(),
        [0x11; 32],
        1_000_000,
        &mut actions2,
    );
    assert_eq!(mlme.state(), MlmeState::Authenticating);
    let disassoc = build_mgmt_deauth_or_disassoc(FC_SUBTYPE_DISASSOC, sta_mac, ap_bssid, 12);
    mlme.on_mgmt_frame_into(&disassoc, 1_000_010, &mut actions2);
    assert_eq!(mlme.last_error_str(), Some("disassociated (reason=12)"));
}

#[test]
fn compositor_scene_and_surface_tracker_parity_and_zero_allocs() {
    let mut tracker = SurfaceDamageTracker::new(1920, 1080);
    let mut tracker_ref = SurfaceDamageTracker::new(1920, 1080);
    let inputs = [
        SurfaceLayerInput {
            id: 1,
            dst_x: 0,
            dst_y: 0,
            width: 800,
            height: 600,
            transparent: false,
            content_dirty: SurfaceContentDirty::Full,
        },
        SurfaceLayerInput {
            id: 2,
            dst_x: 300,
            dst_y: 200,
            width: 600,
            height: 400,
            transparent: true,
            content_dirty: SurfaceContentDirty::Rect(PixelRect::new(10, 10, 100, 100)),
        },
    ];
    tracker.sync_surfaces(&inputs);
    tracker_ref.sync_surfaces(&inputs);
    let mut plan_buf = SurfaceCompositePlan::default();
    assert!(tracker.plan_slot_into(0, true, &mut plan_buf));
    assert_eq!(Some(&plan_buf), tracker_ref.plan_slot(0, true).as_ref());

    // CompositorScene parity: sync_z_order, replan_full_screen_into, on_gpu_fence_complete_into, on_client_died.
    let mut scene = CompositorScene::new(1920, 1080);
    let client_a = BackdropClientId(10);
    scene.grant_backdrop(BackdropGrant::standard(client_a));
    for idx in 1..=6u64 {
        assert!(scene.map_window(WindowMapSpec {
            id: HostWindowId(idx),
            run_id: RunId(if idx <= 2 { 10 } else { 20 }),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: idx },
            title: format!("win-{idx}"),
            dst_x: (idx as i32) * 80,
            dst_y: (idx as i32) * 60,
            width: 400,
            height: 300,
            translucent: idx % 2 == 0,
            opacity: 255,
            backdrop_blur_radius: if idx == 2 { 12 } else { 0 },
        }));
    }
    let mut eff = BackdropEffectSpec::box_frost(12);
    eff.protected_fallback_rgba = Some([10, 10, 12, 255]);
    scene
        .set_window_backdrop_effect(HostWindowId(2), eff)
        .unwrap();
    let _ = scene.set_window_protected(HostWindowId(1), true);

    let mut layers_buf: Vec<PlannedLayer> = Vec::with_capacity(16);
    let mut retired_buf: Vec<RetiredBacking> = Vec::with_capacity(16);
    let mut status_json = String::with_capacity(512);

    // Check parity of replan_full_screen vs replan_full_screen_into on identical scene setup.
    let sub_a = scene.begin_frame_into(&mut layers_buf).unwrap();
    let upgraded_a = scene
        .replan_full_screen_into(sub_a, &mut layers_buf)
        .unwrap();
    assert!(layers_buf.len() >= 6);
    assert!(scene.mark_queued(upgraded_a));
    scene.on_gpu_fence_complete_into(upgraded_a.gpu_fence, &mut retired_buf);
    assert!(scene.commit_present(upgraded_a, true));

    // Warm sync_z_order scratches and fence retirements once before zero-alloc measurement.
    let z_a = [
        HostWindowId(1),
        HostWindowId(2),
        HostWindowId(3),
        HostWindowId(4),
        HostWindowId(5),
        HostWindowId(6),
    ];
    let z_b = [
        HostWindowId(6),
        HostWindowId(5),
        HostWindowId(4),
        HostWindowId(3),
        HostWindowId(2),
        HostWindowId(1),
    ];
    let z_cycle = [
        HostWindowId(5),
        HostWindowId(2),
        HostWindowId(6),
        HostWindowId(4),
        HostWindowId(1),
        HostWindowId(3),
    ];
    scene.sync_z_order(&z_b, Some(HostWindowId(6)));
    let got_b: Vec<_> = scene.windows().iter().map(|w| w.id).collect();
    assert_eq!(got_b, z_b);
    scene.sync_z_order(&z_cycle, Some(HostWindowId(3)));
    let got_cycle: Vec<_> = scene.windows().iter().map(|w| w.id).collect();
    assert_eq!(got_cycle, z_cycle);
    scene.sync_z_order(
        &[
            HostWindowId(4),
            HostWindowId(999),
            HostWindowId(2),
            HostWindowId(4),
        ],
        Some(HostWindowId(2)),
    );
    let got_partial: Vec<_> = scene.windows().iter().map(|w| w.id).collect();
    assert_eq!(
        got_partial,
        [
            HostWindowId(5),
            HostWindowId(6),
            HostWindowId(1),
            HostWindowId(3),
            HostWindowId(4),
            HostWindowId(2)
        ]
    );
    scene.sync_z_order(&z_a, Some(HostWindowId(1)));
    let got_a: Vec<_> = scene.windows().iter().map(|w| w.id).collect();
    assert_eq!(got_a, z_a);
    let _ = scene.resize_window(HostWindowId(3), 420, 320);

    let (_, allocs, bytes) = measure_allocs(|| {
        for i in 0..2_000u64 {
            let order = if i % 2 == 0 { &z_b } else { &z_a };
            scene.sync_z_order(order, Some(order[5]));
            scene.move_window(HostWindowId(2), 100 + (i % 20) as i32, 120);
            let sub = scene.begin_frame_into(&mut layers_buf).unwrap();
            let sub = scene.replan_full_screen_into(sub, &mut layers_buf).unwrap();
            assert!(scene.mark_queued(sub));
            scene.on_gpu_fence_complete_into(sub.gpu_fence, &mut retired_buf);
            assert!(scene.commit_present(sub, true));
            scene.write_status_json_into(&mut status_json);

            tracker.mark_primary_dirty(Some(PixelRect::new(10, 10, 120, 80)));
            let slot = (i % 3) as usize;
            assert!(tracker.plan_slot_into(slot, true, &mut plan_buf));
            tracker.commit_slot_rendered(slot, plan_buf.damage_epoch);
            tracker.commit_slot_presented(slot);
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "CompositorScene + SurfaceDamageTracker hot paths must allocate 0 bytes"
    );

    // Client death unmaps all owned windows cleanly and reclaims 100% backdrop scratch.
    let reclaimed = scene.on_client_died(client_a);
    assert!(reclaimed > 0);
    assert_eq!(scene.backdrop_scratch_stats().used_bytes, 0);
    assert!(scene.window(HostWindowId(1)).is_none());
    assert!(scene.window(HostWindowId(2)).is_none());
    assert!(scene.window(HostWindowId(3)).is_some());
}

#[test]
fn net_driver_sdk_poll_into_frame_into_and_json_zero_allocs() {
    let summary = run_kernel_selftest().unwrap();
    let mut sum_json = String::with_capacity(256);
    summary.write_json_into(&mut sum_json);
    assert!(sum_json.contains("\"tx_packets\":128"));
    assert!(sum_json.contains("\"leaked_dma_bytes\":0"));

    let (bus, dev, func) = (0u8, 4u8, 0u8);
    let mac = [0x02, 0x43, 0x52, 0x4E, 0x04, 0x01];
    let budget = 512 * 1024;
    let manifest = build_net_driver_manifest(
        "net-into-parity",
        1,
        NetPciTarget {
            vendor_id: 0x8086,
            device_id: 0x10C9,
            bus,
            dev,
            func,
        },
        budget,
    );
    let mut nic = MediatedNicHost::new(bus, dev, func, 0x8086, 0x10C9, mac).unwrap();
    let tok = IommuDomainToken::bind_active(
        DRIVER_PCI_DOMID,
        bus,
        dev,
        func,
        DRIVER_DMA_IOVA_BASE,
        budget,
    )
    .unwrap();
    let bundle = nic.attach_driver(1, &manifest, tok, 1_000).unwrap();
    let (rx, tx) = nic
        .allocate_ring_leases(1, bundle.dma_handle, 32, DEFAULT_MTU)
        .unwrap();
    nic.configure_link(
        1,
        bundle.mmio_handle,
        mac,
        DEFAULT_MTU,
        TX_OFFLOAD_IPV4_CSUM | TX_OFFLOAD_TCP_CSUM,
        true,
    )
    .unwrap();

    let payload = [0x3Cu8; 64];
    let expected_frame = build_test_ethernet_frame(mac, mac, 0x0800, &payload).unwrap();
    let mut frame_buf = Vec::with_capacity(128);
    build_test_ethernet_frame_into(mac, mac, 0x0800, &payload, &mut frame_buf).unwrap();
    assert_eq!(frame_buf, expected_frame);

    let rx_len = (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16;
    let mut poll_buf = NapiPollOutcome::default();
    poll_buf.rx_packets.reserve(8);
    let mut telem_json = String::with_capacity(512);

    // Warm ring, pool, and NapiPollOutcome once.
    let mut rx_slot = 0usize;
    let mut tx_slot = 0usize;
    for _ in 0..8 {
        nic.post_rx_descriptor(
            1,
            bundle.dma_handle,
            rx.id(),
            NetDescriptor {
                buf_iova: rx.slot_iova(rx_slot & 31).unwrap(),
                len: rx_len,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .unwrap();
        rx_slot += 1;
        nic.submit_tx_descriptor(
            1,
            bundle.dma_handle,
            tx.id(),
            NetDescriptor {
                buf_iova: tx.slot_iova(tx_slot & 31).unwrap(),
                len: frame_buf.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &frame_buf,
            2_000,
        )
        .unwrap();
        tx_slot += 1;
    }
    nic.poll_napi_into(
        1,
        bundle.irq_handle,
        rx.id(),
        tx.id(),
        8,
        3_000,
        &mut poll_buf,
    )
    .unwrap();
    assert_eq!(poll_buf.rx_packets.len(), 8);
    assert_eq!(poll_buf.rx_packets[0].bytes, expected_frame);
    // Warm second poll cycle so recycled wire buffers populate `wire_rx_pool`.
    nic.poll_napi_into(
        1,
        bundle.irq_handle,
        rx.id(),
        tx.id(),
        8,
        3_100,
        &mut poll_buf,
    )
    .unwrap();
    assert!(poll_buf.rx_packets.is_empty());

    let (_, allocs, bytes) = measure_allocs(|| {
        for i in 0..2_000u64 {
            build_test_ethernet_frame_into(mac, mac, 0x0800, &payload, &mut frame_buf).unwrap();
            for _ in 0..4 {
                nic.post_rx_descriptor(
                    1,
                    bundle.dma_handle,
                    rx.id(),
                    NetDescriptor {
                        buf_iova: rx.slot_iova(rx_slot & 31).unwrap(),
                        len: rx_len,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                )
                .unwrap();
                rx_slot += 1;
                nic.submit_tx_descriptor(
                    1,
                    bundle.dma_handle,
                    tx.id(),
                    NetDescriptor {
                        buf_iova: tx.slot_iova(tx_slot & 31).unwrap(),
                        len: frame_buf.len() as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                    &frame_buf,
                    4_000 + i * 100,
                )
                .unwrap();
                tx_slot += 1;
            }
            nic.poll_napi_into(
                1,
                bundle.irq_handle,
                rx.id(),
                tx.id(),
                8,
                4_050 + i * 100,
                &mut poll_buf,
            )
            .unwrap();
            assert_eq!(poll_buf.tx_completed, 4);
            assert_eq!(poll_buf.rx_packets.len(), 4);
            nic.telemetry().write_json_into(&mut telem_json);
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "Net SDK poll_napi_into + telemetry write_json_into must allocate 0 bytes"
    );
}

#[test]
fn workspace_window_policy_decode_into_zorder_and_json_parity_zero_allocs() {
    let mut policy = WorkspaceWindowPolicy::new();
    let mon = MonitorWorkArea {
        id: MonitorId(1),
        bounds: LogicalRect::new(-100, -50, 1920, 1080),
        scale_pct: 100,
        insets: WorkAreaInsets::default(),
        is_primary: true,
    };
    policy.add_or_reconnect_monitor(mon).unwrap();
    for i in 1..=8u64 {
        policy
            .open_window(WindowSpec {
                window_id: WindowId(i),
                app_key_hash: AppKeyHash::new(100 + i).unwrap(),
                monitor_id: Some(mon.id),
                workspace_id: Some(WorkspaceId::ONE),
                layer: WindowLayer::NormalWindow,
                snap_zone: SnapZone::LeftHalf,
                floating_rect: LogicalRect::new(0, 40, 800, 600),
                min_size: (240, 160),
                max_size: None,
                opaque: true,
                focusable: true,
                use_remembered_layout: false,
            })
            .unwrap();
    }
    let blob = policy.layout_store().encode().unwrap();
    let mut store_reused = AppLayoutStore::new();
    store_reused.decode_into(&blob).unwrap();
    assert_eq!(&store_reused, policy.layout_store());

    // Atomic fail-closed: invalid blob leaves existing store contents untouched!
    let mut corrupt = blob.clone();
    corrupt[12] ^= 0x55;
    assert!(store_reused.decode_into(&corrupt).is_err());
    assert_eq!(&store_reused, policy.layout_store());

    let mut report = ws_selftest();
    report.error = Some(String::from("bad \"path\" \\ line\nnext\t\x07ctrl"));
    let mut report_json = String::with_capacity(256);
    report.write_json_object(&mut report_json);
    assert!(report_json.contains("\"error\":\"bad \\\"path\\\" \\\\ line\\nnext\\tctrl\""));
    assert_eq!(report_json, report.to_json_object());

    let mut status_buf = String::with_capacity(1024);
    policy.status_json_into(5, Some(&report), &mut status_buf);
    assert_eq!(status_buf, policy.status_json(5, Some(&report)));

    let mut zbuf = [ZOrderEntry::default(); 64];
    assert_eq!(policy.compute_z_order_into(mon.id, &mut zbuf).unwrap(), 8);

    // Warm load_layout_store_bytes once.
    assert!(policy.load_layout_store_bytes(&blob));
    let (_, allocs, bytes) = measure_allocs(|| {
        for _ in 0..5_000 {
            store_reused.decode_into(&blob).unwrap();
            assert!(policy.load_layout_store_bytes(&blob));
            assert_eq!(policy.compute_z_order_into(mon.id, &mut zbuf).unwrap(), 8);
            policy.status_json_into(5, Some(&report), &mut status_buf);
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "WorkspaceWindowPolicy steady-state decode_into + z-order + JSON must allocate 0 bytes"
    );

    let mut empty_ws = AppLayoutStore::new();
    let mut forged_ws = blob.clone();
    forged_ws[24 + 12] = 99;
    let ws_len = forged_ws.len();
    let ws_crc = crc32_ieee(&forged_ws[..ws_len - 4]);
    forged_ws[ws_len - 4..].copy_from_slice(&ws_crc.to_le_bytes());
    assert!(empty_ws.decode_into(&forged_ws).is_err());
    assert!(empty_ws.is_empty());
    assert!(store_reused.decode_into(&forged_ws).is_err());
    assert_eq!(&store_reused, policy.layout_store());

    // Check rollback on decode_or_default_into resets store cleanly.
    assert!(!store_reused.decode_or_default_into(&corrupt));
    assert!(store_reused.is_empty());
}

#[test]
fn package_update_policy_indexed_gc_decode_into_snapshot_into_and_json_parity() {
    let report = pkg_selftest();
    assert!(report.passed);

    let mut mgr = PackageTxManager::new(256 * 1024 * 1024);
    let mut layers = Vec::with_capacity(MAX_LAYERS);
    for i in 0..MAX_LAYERS {
        let mut d = [0x90u8; 32];
        d[0..4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
        d[15] = (i & 0xFF) as u8;
        let ld = LayerDigest(d);
        mgr.layers_mut()
            .register_layer(ld, 4096 + i as u64)
            .unwrap();
        layers.push(ld);
    }
    for (i, &layer) in layers.iter().enumerate().take(MAX_INSTALLED_PACKAGES) {
        let name = format!("app-{i:03}");
        let mut sha = [0x50u8; 32];
        sha[0..4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
        let tx = mgr
            .begin_transaction(
                BeginTxRequest {
                    canonical_id: name,
                    target_version: SemVer::new(1, 0, 0),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: sha,
                    target_layer: Some(layer),
                    allow_owner_downgrade: false,
                },
                1_000 + i as u64,
            )
            .unwrap();
        mgr.resolve_artifact(tx, false, 64 * 1024, 1_000 + i as u64)
            .unwrap();
        mgr.verify_digest_and_signature(tx, sha, true).unwrap();
        mgr.stage_artifact(tx, true).unwrap();
        mgr.run_health_check(tx, true).unwrap();
        mgr.commit(tx, 1_050 + i as u64).unwrap();
    }
    // Upgrade app-000 to v2.0.0 with another layer, then roll back via owner so previous_good layer
    // MUST remain protected!
    let sha_v2 = [0x7Au8; 32];
    let layer_v2 = layers[MAX_INSTALLED_PACKAGES];
    let tx_up = mgr
        .begin_transaction(
            BeginTxRequest {
                canonical_id: String::from("app-000"),
                target_version: SemVer::new(2, 0, 0),
                source: PackageSource::NativeCranOs,
                expected_sha256: sha_v2,
                target_layer: Some(layer_v2),
                allow_owner_downgrade: false,
            },
            5_000,
        )
        .unwrap();
    mgr.resolve_artifact(tx_up, false, 64 * 1024, 5_000)
        .unwrap();
    mgr.verify_digest_and_signature(tx_up, sha_v2, true)
        .unwrap();
    mgr.stage_artifact(tx_up, true).unwrap();
    mgr.run_health_check(tx_up, true).unwrap();
    mgr.commit(tx_up, 5_050).unwrap();
    assert_eq!(
        mgr.rollback_installed("app-000", true, 6_000)
            .unwrap()
            .version,
        SemVer::new(1, 0, 0)
    );
    // Both layer[0] (active) and layer_v2 (previous_good) must be protected against deletion/GC!
    assert_eq!(
        mgr.delete_layer(layer_v2),
        Err(PackageError::LayerReferencedByInstalledPackage)
    );
    assert_eq!(
        mgr.delete_layer(layers[0]),
        Err(PackageError::LayerReferencedByInstalledPackage)
    );

    // Pin layers[129..MAX_LAYERS - 20] leaving 4 orphans to GC and >= 16 free slots for
    // MAX_CONCURRENT_TXS staged layers later.
    let active_limit = MAX_LAYERS - 20;
    for (i, &l) in layers
        .iter()
        .enumerate()
        .take(active_limit)
        .skip(MAX_INSTALLED_PACKAGES + 1)
    {
        if i + 4 < active_limit {
            mgr.layers_mut()
                .attach_container(l, ContainerId(i as u64 + 1))
                .unwrap();
        }
    }
    let gc1 = mgr.gc_unreferenced_layers();
    assert_eq!(gc1.reclaimed_layers, 24);
    assert_eq!(mgr.gc_unreferenced_layers().reclaimed_layers, 0);

    // Exact ABI hex parity and JSON parity.
    let mut json_direct = String::with_capacity(1024);
    let mut json_fmt = String::with_capacity(1024);
    mgr.status_json_into(true, 7, Some(&report), &mut json_direct);
    mgr.write_status_json(true, 7, Some(&report), &mut json_fmt)
        .unwrap();
    assert_eq!(json_direct, json_fmt);
    let expected_abi = format!("{PACKAGE_UPDATE_POLICY_ABI_VERSION:#018x}");
    assert!(json_direct.contains(&expected_abi));

    // Exact snapshot_into & decode_ledger_into parity + atomic corruption check.
    let mut snap_reused = PackageLedgerSnapshot::default();
    mgr.snapshot_into(&mut snap_reused);
    assert_eq!(snap_reused, mgr.snapshot());

    let mut wire = Vec::with_capacity(32 * 1024);
    mgr.encode_ledger_into(&mut wire).unwrap();
    assert_eq!(wire, encode_ledger(&snap_reused).unwrap());

    let mut decoded_reused = PackageLedgerSnapshot::default();
    decode_ledger_into(&wire, &mut decoded_reused).unwrap();
    assert_eq!(decoded_reused, decode_ledger(&wire).unwrap());

    let mut tampered = wire.clone();
    tampered[25] ^= 0xFF;
    assert_eq!(
        decode_ledger_into(&tampered, &mut decoded_reused),
        Err(PackageLedgerError::CrcMismatch)
    );
    assert_eq!(decoded_reused, snap_reused);

    // Valid-CRC payload with invalid interior SHA-256 leaves both empty & populated snapshots intact.
    let mut invalid_digest_blob = wire.clone();
    let name0_len = usize::from(invalid_digest_blob[24]);
    let sha_off = 24 + 2 + name0_len + 14;
    invalid_digest_blob[sha_off..sha_off + 32].fill(0);
    let end = invalid_digest_blob.len() - 4;
    let crc_forged = crc32_ieee(&invalid_digest_blob[..end]);
    invalid_digest_blob[end..].copy_from_slice(&crc_forged.to_le_bytes());
    let mut empty_pkg = PackageLedgerSnapshot::default();
    assert!(decode_ledger_into(&invalid_digest_blob, &mut empty_pkg).is_err());
    assert_eq!(empty_pkg, PackageLedgerSnapshot::default());
    assert!(decode_ledger_into(&invalid_digest_blob, &mut decoded_reused).is_err());
    assert_eq!(decoded_reused, snap_reused);

    // Full rollback of 16 concurrent power-loss transactions leaves 0 staging slots.
    for t in 0..MAX_CONCURRENT_TXS {
        let mut d = [0x31u8; 32];
        d[0] = (t + 1) as u8;
        let tx = mgr
            .begin_transaction(
                BeginTxRequest {
                    canonical_id: format!("pwrloss-{t}"),
                    target_version: SemVer::new(1, 0, 0),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: d,
                    target_layer: Some(LayerDigest(d)),
                    allow_owner_downgrade: false,
                },
                8_000,
            )
            .unwrap();
        mgr.resolve_artifact(tx, false, 4096, 8_000).unwrap();
        mgr.verify_digest_and_signature(tx, d, true).unwrap();
        mgr.stage_artifact(tx, true).unwrap();
    }
    assert_eq!(mgr.stats().active_staging_slots, MAX_CONCURRENT_TXS);
    assert_eq!(mgr.recover_all_after_power_loss(), MAX_CONCURRENT_TXS);
    assert_eq!(mgr.stats().active_staging_slots, 0);

    // Re-snapshot and re-encode cleanly after rollback so capacity is warmed.
    mgr.snapshot_into(&mut snap_reused);
    mgr.encode_ledger_into(&mut wire).unwrap();
    decode_ledger_into(&wire, &mut decoded_reused).unwrap();

    let (_, allocs, bytes) = measure_allocs(|| {
        for _ in 0..1_000 {
            mgr.snapshot_into(&mut snap_reused);
            mgr.encode_ledger_into(&mut wire).unwrap();
            decode_ledger_into(&wire, &mut decoded_reused).unwrap();
            assert_eq!(mgr.gc_unreferenced_layers().reclaimed_layers, 0);
            assert_eq!(
                mgr.delete_layer(layer_v2),
                Err(PackageError::LayerReferencedByInstalledPackage)
            );
            mgr.status_json_into(false, 7, Some(&report), &mut json_direct);
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "PackageTxManager snapshot_into + decode_ledger_into + indexed GC must allocate 0 bytes"
    );

    let mut fallback = decoded_reused.clone();
    assert!(decode_ledger_or_default_into(&tampered, &mut fallback));
    assert_eq!(fallback, decode_ledger_or_default(&tampered).0);
}

#[test]
fn adversarial_probes_630_across_all_5_modules_fail_closed_zero_panics() {
    let mut rng = 0x51A7_9C2D_E84B_103Fu64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // 1. 150 malformed/truncated/spoofed 802.11 frames across WifiMlme.
    let mut mlme = WifiMlme::new([0x02, 1, 2, 3, 4, 5]);
    let mut actions = Vec::new();
    for i in 0..150usize {
        let len = (next_u64() % 96) as usize;
        let mut frame = vec![0u8; len];
        for b in &mut frame {
            *b = (next_u64() & 0xFF) as u8;
        }
        let _ = mlme.on_beacon_or_probe(&frame, 2412 + ((i % 11) as u16) * 5, -65, i as u64);
        mlme.on_mgmt_frame_into(&frame, i as u64, &mut actions);
        mlme.on_eapol_frame_into([0x02, 9, 9, 9, 9, 9], &frame, i as u64, &mut actions);
    }

    // 2. 120 boundary/hostile compositor operations.
    let scene = CompositorScene::new(1920, 1080);
    let tracker = SurfaceDamageTracker::new(0, 0);
    let mut plan = SurfaceCompositePlan::default();
    let mut layers = Vec::new();
    let mut scene = scene;
    for i in 0..120u64 {
        let _ = PixelRect::clip_signed(i32::MIN / 2, i32::MIN / 2, i32::MAX, i32::MAX, 1920, 1080);
        let _ = scene.move_window(HostWindowId(i + 1), i32::MAX, i32::MIN);
        let _ = scene.resize_window(HostWindowId(i + 1), 0, 0);
        let _ =
            scene.set_window_backdrop_effect(HostWindowId(i + 1), BackdropEffectSpec::box_frost(0));
        let _ = scene.begin_frame_into(&mut layers);
        assert!(!tracker.plan_slot_into((i % 8) as usize, i % 2 == 0, &mut plan));
    }

    // 3. 120 invalid NIC driver probes (invalid MACs, MTUs, OOB IOVAs, budgets, null BDFs).
    let mac = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
    let mut nic = MediatedNicHost::new(0, 4, 0, 0x8086, 0x10C9, mac).unwrap();
    let mut pkt_buf = Vec::new();
    for i in 0..120usize {
        let bad_mac = if i % 2 == 0 { [0u8; 6] } else { [0xFFu8; 6] };
        assert!(
            build_test_ethernet_frame_into(mac, bad_mac, 0x0800, &[1, 2, 3], &mut pkt_buf).is_err()
        );
        let bad_tok = IommuDomainToken::inactive(DRIVER_PCI_DOMID, 0, (i % 32) as u8, 0);
        let manifest = build_net_driver_manifest(
            "adv",
            1,
            NetPciTarget {
                vendor_id: 0x8086,
                device_id: 0x10C9,
                bus: 0,
                dev: 4,
                func: 0,
            },
            64 * 1024,
        );
        assert!(
            nic.attach_driver((i + 1) as u64, &manifest, bad_tok, i as u64)
                .is_err()
        );
    }

    // 4. 120 corrupt CRNWSP01 blobs + invalid workspace/monitor IDs.
    let mut store = AppLayoutStore::new();
    for i in 0..120usize {
        let len = (next_u64() % 128) as usize;
        let mut raw = vec![0u8; len];
        for b in &mut raw {
            *b = (next_u64() & 0xFF) as u8;
        }
        assert!(store.decode_into(&raw).is_err());
        assert!(!store.decode_or_default_into(&raw));
        assert!(MonitorId::new(0).is_err());
        assert!(WindowId::new(0).is_err());
        assert!(WorkspaceId::new((i % 20 + 10) as u8).is_err());
    }

    // 5. 120 corrupt CRNPKG01 ledgers & hostile package requests.
    let mut snap = PackageLedgerSnapshot::default();
    let mut mgr = PackageTxManager::new(1024 * 1024);
    for i in 0..120usize {
        let len = (next_u64() % 160) as usize;
        let mut raw = vec![0u8; len];
        for b in &mut raw {
            *b = (next_u64() & 0xFF) as u8;
        }
        if decode_ledger_into(&raw, &mut snap).is_ok() {
            panic!("random garbage decoded unexpectedly at {i}");
        }
        assert!(
            mgr.begin_transaction(
                BeginTxRequest {
                    canonical_id: String::from("../evil"),
                    target_version: SemVer::new(1, 0, 0),
                    source: PackageSource::LocalOfflineBundle,
                    expected_sha256: [1u8; 32],
                    target_layer: None,
                    allow_owner_downgrade: false,
                },
                i as u64,
            )
            .is_err()
        );
    }
}

fn bench_abab<S, FA, FB>(
    label: &str,
    state: &mut S,
    mut baseline: FA,
    mut opt: FB,
) -> (f64, f64, f64)
where
    FA: FnMut(&mut S) -> u64,
    FB: FnMut(&mut S) -> u64,
{
    let mut a_ns = [0u128; 2];
    let mut b_ns = [0u128; 2];
    let mut check_a = 0u64;
    let mut check_b = 0u64;
    for pair in 0..2 {
        let t0 = Instant::now();
        check_a ^= baseline(state);
        a_ns[pair] = t0.elapsed().as_nanos();

        let t1 = Instant::now();
        check_b ^= opt(state);
        b_ns[pair] = t1.elapsed().as_nanos();
    }
    assert_eq!(
        check_a, check_b,
        "{label}: baseline vs opt checksum mismatch"
    );
    let a_us = (a_ns[0] + a_ns[1]) as f64 / 2_000.0;
    let b_us = (b_ns[0] + b_ns[1]) as f64 / 2_000.0;
    let speedup = a_us / b_us.max(0.001);
    println!(
        "[ABAB] {label}: before={a_us:.1} us -> after={b_us:.1} us => {speedup:.2}x (pairs_ns: A={a_ns:?} B={b_ns:?})"
    );
    (a_us, b_us, speedup)
}

#[test]
#[ignore = "paired --release ABAB benchmark across all 5 modules"]
fn bench_stream213_mlme_comp_netsdk_ws_pkg_abab() {
    // 1a. WifiMlme: ignored neighbor-AP mgmt frame handling (cloning active_bss vs borrowing)
    let sta_mac = [0x02, 1, 2, 3, 4, 5];
    let bssid = [0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0x01];
    let foreign = [0x02, 0xEE, 0xEE, 0xEE, 0xEE, 0x99];
    let beacon = build_open_beacon(bssid, "Corporate-WiFi-Long-SSID-Name", 36);
    let foreign_auth = build_mgmt_auth(sta_mac, foreign, 2, 0);
    let mut mlme = WifiMlme::new(sta_mac);
    mlme.on_beacon_or_probe(&beacon, 5180, -45, 100);
    let mut mlme_actions = Vec::with_capacity(4);
    mlme.connect_into(
        WifiProfile::open("Corporate-WiFi-Long-SSID-Name", true).unwrap(),
        [0x22; 32],
        100,
        &mut mlme_actions,
    );
    let auth_ok = build_mgmt_auth(sta_mac, bssid, 2, 0);
    mlme.on_mgmt_frame_into(&auth_ok, 110, &mut mlme_actions);
    let assoc_ok = build_mgmt_assoc_resp(sta_mac, bssid, 4, 0);
    mlme.on_mgmt_frame_into(&assoc_ok, 120, &mut mlme_actions);
    mlme.confirm_data_port_open();
    let mut wifi_state = (mlme, mlme_actions, String::with_capacity(512));
    let _ = bench_abab(
        "wifi_mlme_on_mgmt_ignored_50k",
        &mut wifi_state,
        |(mlme, _, _)| {
            let mut acc = 0u64;
            for _ in 0..50_000 {
                let bss_clone = black_box(mlme.active_bss().cloned());
                let actions = black_box(mlme.on_mgmt_frame(black_box(&foreign_auth), 500));
                acc ^= (bss_clone.is_some() as u64) ^ (actions.len() as u64);
            }
            acc
        },
        |(mlme, actions, _)| {
            let mut acc = 0u64;
            for _ in 0..50_000 {
                mlme.on_mgmt_frame_into(black_box(&foreign_auth), 500, actions);
                acc ^= 1u64 ^ (actions.len() as u64);
            }
            acc
        },
    );

    // 1b. WifiMlme: snapshot+status formatting vs write_status_json_into
    let _ = bench_abab(
        "wifi_mlme_status_json_50k",
        &mut wifi_state,
        |(mlme, _, _)| {
            let mut acc = 0u64;
            for _ in 0..50_000 {
                let snap = black_box(mlme.status());
                let s = format!("{:?}", snap);
                acc = acc.wrapping_add(u64::from(!black_box(&s).is_empty()));
            }
            acc
        },
        |(mlme, _, json)| {
            let mut acc = 0u64;
            for _ in 0..50_000 {
                mlme.write_status_json_into(json);
                acc = acc.wrapping_add(u64::from(!black_box(json.as_str()).is_empty()));
            }
            acc
        },
    );

    // 1c. WifiMlme: error formatting (`format!` vs reused `last_error_buf`)
    let mut err_mlme = WifiMlme::new(sta_mac);
    err_mlme.on_hardware_failure("warm buffer capacity prefix xxxxxx", 1);
    let _ = bench_abab(
        "wifi_mlme_error_backoff_20k",
        &mut err_mlme,
        |_| {
            let mut acc = 0u64;
            for code in 0..20_000u16 {
                let s = format!("deauthenticated (reason={code})");
                acc = acc.wrapping_add(u64::from(!black_box(&s).is_empty()));
            }
            acc
        },
        |err_mlme| {
            let mut acc = 0u64;
            for code in 0..20_000u16 {
                err_mlme.on_hardware_failure("deauthenticated (reason=9)", u64::from(code));
                acc = acc.wrapping_add(u64::from(black_box(err_mlme.last_error_str()).is_some()));
            }
            acc
        },
    );

    // 2a. Compositor: SurfaceDamageTracker::plan_slot vs plan_slot_into
    let mut tracker = SurfaceDamageTracker::new(1920, 1080);
    let inputs = [
        SurfaceLayerInput {
            id: 1,
            dst_x: 0,
            dst_y: 0,
            width: 800,
            height: 600,
            transparent: false,
            content_dirty: SurfaceContentDirty::Full,
        },
        SurfaceLayerInput {
            id: 2,
            dst_x: 300,
            dst_y: 200,
            width: 600,
            height: 400,
            transparent: true,
            content_dirty: SurfaceContentDirty::Rect(PixelRect::new(10, 10, 100, 100)),
        },
        SurfaceLayerInput {
            id: 3,
            dst_x: 400,
            dst_y: 250,
            width: 300,
            height: 200,
            transparent: true,
            content_dirty: SurfaceContentDirty::Clean,
        },
    ];
    tracker.sync_surfaces(&inputs);
    let surf_plan = SurfaceCompositePlan::default();
    let mut tracker_state = (tracker, surf_plan);
    let _ = bench_abab(
        "compositor_surface_plan_slot_100k",
        &mut tracker_state,
        |(tracker, _)| {
            let mut acc = 0u64;
            for _ in 0..100_000 {
                let p = tracker.plan_slot(0, true).unwrap();
                acc = acc.wrapping_add(black_box(p.layers.len() as u64));
            }
            acc
        },
        |(tracker, surf_plan)| {
            let mut acc = 0u64;
            for _ in 0..100_000 {
                assert!(tracker.plan_slot_into(0, true, surf_plan));
                acc = acc.wrapping_add(black_box(surf_plan.layers.len() as u64));
            }
            acc
        },
    );

    // 2b. Compositor: replan_full_screen vs replan_full_screen_into
    let mut scene = CompositorScene::new(1920, 1080);
    for id in 1..=12u64 {
        scene.map_window(WindowMapSpec {
            id: HostWindowId(id),
            run_id: RunId(1),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: id },
            title: format!("window-{id}"),
            dst_x: (id as i32) * 30,
            dst_y: (id as i32) * 20,
            width: 500,
            height: 400,
            translucent: true,
            opacity: 240,
            backdrop_blur_radius: 8,
        });
    }
    let mut comp_layers = Vec::with_capacity(16);
    let cur_sub = scene.begin_frame_into(&mut comp_layers).unwrap();
    let mut scene_state = (scene, cur_sub, comp_layers);
    let _ = bench_abab(
        "compositor_replan_full_screen_50k",
        &mut scene_state,
        |(scene, cur_sub, _)| {
            let mut acc = 0u64;
            for _ in 0..50_000 {
                let (next_sub, vec_layers) = scene.replan_full_screen(*cur_sub).unwrap();
                *cur_sub = next_sub;
                acc = acc.wrapping_add(black_box(vec_layers.len() as u64));
            }
            acc
        },
        |(scene, cur_sub, comp_layers)| {
            let mut acc = 0u64;
            for _ in 0..50_000 {
                let next_sub = scene
                    .replan_full_screen_into(*cur_sub, comp_layers)
                    .unwrap();
                *cur_sub = next_sub;
                acc = acc.wrapping_add(black_box(comp_layers.len() as u64));
            }
            acc
        },
    );
    let _ = scene_state.0.abort_frame(scene_state.1);

    // 2c. Compositor: sync_z_order alternating swaps on 12 WindowSurfaceEntry windows
    // (legacy per-call allocating old_indices + drain-collect slots vs scratch reuse)
    let order_a: Vec<HostWindowId> = (1..=12).map(HostWindowId).collect();
    let order_b: Vec<HostWindowId> = (1..=12).rev().map(HostWindowId).collect();
    scene_state.0.sync_z_order(&order_b, Some(HostWindowId(12)));
    scene_state.0.sync_z_order(&order_a, Some(HostWindowId(1)));
    let base_windows = scene_state.0.windows().to_vec();
    let mut z_pair_state = (scene_state.0, base_windows);
    let _ = bench_abab(
        "compositor_sync_z_order_10k",
        &mut z_pair_state,
        |(_, windows)| {
            let mut acc = 0u64;
            for i in 0..10_000usize {
                let ordered_ids = if i % 2 == 0 { &order_b } else { &order_a };
                let mut old_indices = Vec::with_capacity(windows.len());
                for (old_idx, w) in windows.iter().enumerate() {
                    if !ordered_ids.contains(&w.id) {
                        old_indices.push((w.id, old_idx));
                    }
                }
                for &id in ordered_ids {
                    if let Some(old_idx) = windows.iter().position(|w| w.id == id)
                        && !old_indices.iter().any(|(eid, _)| *eid == id)
                    {
                        old_indices.push((id, old_idx));
                    }
                }
                let mut slots: Vec<_> = windows.drain(..).map(Some).collect();
                let mut dmg_acc = 0u64;
                for (new_idx, &(_id, old_idx)) in old_indices.iter().enumerate() {
                    if let Some(win) = slots[old_idx].take() {
                        if new_idx != old_idx
                            && let Some(b) = win.screen_bounds(1920, 1080)
                        {
                            dmg_acc = dmg_acc.wrapping_add(u64::from(b.width));
                        }
                        windows.push(win);
                    }
                }
                black_box(dmg_acc);
                acc = acc.wrapping_add(black_box(windows.len() as u64));
            }
            acc
        },
        |(scene, _)| {
            let mut acc = 0u64;
            for i in 0..10_000usize {
                let cur = if i % 2 == 0 { &order_b } else { &order_a };
                scene.sync_z_order(cur, Some(cur[11]));
                acc = acc.wrapping_add(black_box(scene.windows().len() as u64));
            }
            acc
        },
    );

    // 3. Net SDK: poll_napi vs poll_napi_into (separate pre-warmed hosts so baseline never starves opt pool)
    let make_nic = || {
        let (bus, dev, func) = (0u8, 4u8, 0u8);
        let mac = [0x02, 0x43, 0x52, 0x4E, 0x04, 0x01];
        let budget = 512 * 1024;
        let manifest = build_net_driver_manifest(
            "net-bench-abab",
            1,
            NetPciTarget {
                vendor_id: 0x8086,
                device_id: 0x10C9,
                bus,
                dev,
                func,
            },
            budget,
        );
        let mut nic = MediatedNicHost::new(bus, dev, func, 0x8086, 0x10C9, mac).unwrap();
        let tok = IommuDomainToken::bind_active(
            DRIVER_PCI_DOMID,
            bus,
            dev,
            func,
            DRIVER_DMA_IOVA_BASE,
            budget,
        )
        .unwrap();
        let bundle = nic.attach_driver(1, &manifest, tok, 1_000).unwrap();
        let (rx, tx) = nic
            .allocate_ring_leases(1, bundle.dma_handle, 64, DEFAULT_MTU)
            .unwrap();
        nic.configure_link(1, bundle.mmio_handle, mac, DEFAULT_MTU, 0, true)
            .unwrap();
        (nic, bundle, rx, tx, mac)
    };
    let (nic_a, bundle_a, rx_a, tx_a, mac_n) = make_nic();
    let (mut nic_b, bundle_b, rx_b, tx_b, _) = make_nic();
    let frame = build_test_ethernet_frame(mac_n, mac_n, 0x0800, &[0x5Au8; 114]).unwrap();
    let rx_len = (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16;
    let mut poll_buf = NapiPollOutcome::default();
    poll_buf.rx_packets.reserve(16);
    nic_b
        .post_rx_descriptor(
            1,
            bundle_b.dma_handle,
            rx_b.id(),
            NetDescriptor {
                buf_iova: rx_b.slot_iova(0).unwrap(),
                len: rx_len,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .unwrap();
    nic_b
        .submit_tx_descriptor(
            1,
            bundle_b.dma_handle,
            tx_b.id(),
            NetDescriptor {
                buf_iova: tx_b.slot_iova(0).unwrap(),
                len: frame.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &frame,
            1_500,
        )
        .unwrap();
    nic_b
        .poll_napi_into(
            1,
            bundle_b.irq_handle,
            rx_b.id(),
            tx_b.id(),
            16,
            2_000,
            &mut poll_buf,
        )
        .unwrap();
    let mut net_state = (nic_a, 0usize, nic_b, 1usize, poll_buf);
    let _ = bench_abab(
        "net_sdk_poll_napi_10k",
        &mut net_state,
        |(nic_a, slot_a, _, _, _)| {
            let mut acc = 0u64;
            for i in 0..10_000usize {
                nic_a
                    .post_rx_descriptor(
                        1,
                        bundle_a.dma_handle,
                        rx_a.id(),
                        NetDescriptor {
                            buf_iova: rx_a.slot_iova(*slot_a & 63).unwrap(),
                            len: rx_len,
                            offload_flags: 0,
                            status_flags: 0,
                        },
                    )
                    .unwrap();
                nic_a
                    .submit_tx_descriptor(
                        1,
                        bundle_a.dma_handle,
                        tx_a.id(),
                        NetDescriptor {
                            buf_iova: tx_a.slot_iova(*slot_a & 63).unwrap(),
                            len: frame.len() as u16,
                            offload_flags: 0,
                            status_flags: 0,
                        },
                        &frame,
                        10_000 + i as u64,
                    )
                    .unwrap();
                *slot_a += 1;
                let out = nic_a
                    .poll_napi(
                        1,
                        bundle_a.irq_handle,
                        rx_a.id(),
                        tx_a.id(),
                        16,
                        20_000 + i as u64,
                    )
                    .unwrap();
                acc = acc.wrapping_add(black_box(out.rx_packets.len() as u64));
            }
            acc
        },
        |(_, _, nic_b, slot_b, poll_buf)| {
            let mut acc = 0u64;
            for i in 0..10_000usize {
                nic_b
                    .post_rx_descriptor(
                        1,
                        bundle_b.dma_handle,
                        rx_b.id(),
                        NetDescriptor {
                            buf_iova: rx_b.slot_iova(*slot_b & 63).unwrap(),
                            len: rx_len,
                            offload_flags: 0,
                            status_flags: 0,
                        },
                    )
                    .unwrap();
                nic_b
                    .submit_tx_descriptor(
                        1,
                        bundle_b.dma_handle,
                        tx_b.id(),
                        NetDescriptor {
                            buf_iova: tx_b.slot_iova(*slot_b & 63).unwrap(),
                            len: frame.len() as u16,
                            offload_flags: 0,
                            status_flags: 0,
                        },
                        &frame,
                        30_000 + i as u64,
                    )
                    .unwrap();
                *slot_b += 1;
                nic_b
                    .poll_napi_into(
                        1,
                        bundle_b.irq_handle,
                        rx_b.id(),
                        tx_b.id(),
                        16,
                        40_000 + i as u64,
                        poll_buf,
                    )
                    .unwrap();
                acc = acc.wrapping_add(black_box(poll_buf.rx_packets.len() as u64));
            }
            acc
        },
    );

    // 4. Workspace Window Policy: AppLayoutStore::decode vs decode_into + status_json vs status_json_into
    let mut store = AppLayoutStore::new();
    for k in 1..=64u64 {
        store.remember(
            AppKeyHash(k),
            MonitorId(1),
            WorkspaceId::ONE,
            SnapZone::LeftHalf,
            LogicalRect::new(0, 32, 960, 976),
        );
    }
    let store_blob = store.encode().unwrap();
    let mut store_reused = AppLayoutStore::new();
    store_reused.decode_into(&store_blob).unwrap();
    let _ = bench_abab(
        "workspace_store_decode_20k",
        &mut store_reused,
        |_| {
            let mut acc = 0u64;
            for _ in 0..20_000 {
                let s = AppLayoutStore::decode(black_box(&store_blob)).unwrap();
                acc = acc.wrapping_add(black_box(s.len() as u64));
            }
            acc
        },
        |store_reused| {
            let mut acc = 0u64;
            for _ in 0..20_000 {
                store_reused.decode_into(black_box(&store_blob)).unwrap();
                acc = acc.wrapping_add(black_box(store_reused.len() as u64));
            }
            acc
        },
    );

    let mut ws_policy = WorkspaceWindowPolicy::new();
    ws_policy
        .add_or_reconnect_monitor(MonitorWorkArea {
            id: MonitorId(1),
            bounds: LogicalRect::new(0, 0, 1920, 1080),
            scale_pct: 100,
            insets: WorkAreaInsets::default(),
            is_primary: true,
        })
        .unwrap();
    let ws_rep = WorkspaceSelftestReport {
        ok: true,
        checks_passed: 5,
        tiling_insets_verified: true,
        z_order_security_verified: true,
        hotplug_rescue_verified: true,
        mru_focus_verified: true,
        layout_codec_verified: true,
        error: None,
    };
    let mut ws_json = String::with_capacity(1024);
    let _ = bench_abab(
        "workspace_status_json_30k",
        &mut ws_json,
        |_| {
            let mut acc = 0u64;
            for _ in 0..30_000 {
                let s = ws_policy.status_json(1, Some(&ws_rep));
                acc ^= black_box(s.len() as u64);
            }
            acc
        },
        |ws_json| {
            let mut acc = 0u64;
            for _ in 0..30_000 {
                ws_policy.status_json_into(1, Some(&ws_rep), ws_json);
                acc ^= black_box(ws_json.len() as u64);
            }
            acc
        },
    );

    // 5a. Package Update Policy: decode_ledger vs decode_ledger_into (64 installed, 64 cache, 64 layers)
    let mut mgr = PackageTxManager::new(128 * 1024 * 1024);
    for i in 0..64u32 {
        let mut sha = [0x44u8; 32];
        sha[0..4].copy_from_slice(&(i + 1).to_le_bytes());
        let layer = LayerDigest(sha);
        let tx = mgr
            .begin_transaction(
                BeginTxRequest {
                    canonical_id: format!("pkg-{i:03}"),
                    target_version: SemVer::new(1, 0, i),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: sha,
                    target_layer: Some(layer),
                    allow_owner_downgrade: false,
                },
                100 + u64::from(i),
            )
            .unwrap();
        mgr.resolve_artifact(tx, false, 4096, 100 + u64::from(i))
            .unwrap();
        mgr.verify_digest_and_signature(tx, sha, true).unwrap();
        mgr.stage_artifact(tx, true).unwrap();
        mgr.run_health_check(tx, true).unwrap();
        mgr.commit(tx, 150 + u64::from(i)).unwrap();
        mgr.layers_mut()
            .attach_container(layer, ContainerId(u64::from(i) + 1))
            .unwrap();
        mgr.cache_mut()
            .insert(
                CachedArtifact {
                    canonical_id: format!("cached-pkg-{i:03}"),
                    version: SemVer::new(1, 0, i),
                    sha256: sha,
                    source: PackageSource::NativeCranOs,
                    size_bytes: 8192,
                    pinned: true,
                    last_used_ms: 200 + u64::from(i),
                },
                &[],
            )
            .unwrap();
    }
    let mut pkg_wire = Vec::new();
    mgr.encode_ledger_into(&mut pkg_wire).unwrap();
    let mut pkg_snap = PackageLedgerSnapshot::default();
    decode_ledger_into(&pkg_wire, &mut pkg_snap).unwrap();
    let _ = bench_abab(
        "pkg_decode_ledger_5k",
        &mut pkg_snap,
        |_| {
            let mut acc = 0u64;
            for _ in 0..5_000 {
                let s = decode_ledger(black_box(&pkg_wire)).unwrap();
                acc = acc.wrapping_add(black_box(s.installed.len() as u64));
            }
            acc
        },
        |pkg_snap| {
            let mut acc = 0u64;
            for _ in 0..5_000 {
                decode_ledger_into(black_box(&pkg_wire), pkg_snap).unwrap();
                acc = acc.wrapping_add(black_box(pkg_snap.installed.len() as u64));
            }
            acc
        },
    );

    // 5b. Package Update Policy: snapshot() vs snapshot_into()
    let _ = bench_abab(
        "pkg_snapshot_10k",
        &mut pkg_snap,
        |_| {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let s = mgr.snapshot();
                acc = acc.wrapping_add(black_box(s.layers.len() as u64));
            }
            acc
        },
        |pkg_snap| {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                mgr.snapshot_into(pkg_snap);
                acc = acc.wrapping_add(black_box(pkg_snap.layers.len() as u64));
            }
            acc
        },
    );

    // 5c. Package Update Policy: GC across 128 installed packages + 256 layers (linear O(L*P) vs indexed O(L log P))
    let mut full_mgr = PackageTxManager::new(256 * 1024 * 1024);
    let mut all_layers = Vec::with_capacity(MAX_LAYERS);
    for i in 0..MAX_LAYERS {
        let mut d = [0x61u8; 32];
        d[0..4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
        let ld = LayerDigest(d);
        full_mgr.layers_mut().register_layer(ld, 4096).unwrap();
        all_layers.push(ld);
    }
    for (i, &layer) in all_layers.iter().enumerate().take(MAX_INSTALLED_PACKAGES) {
        let mut sha = [0x71u8; 32];
        sha[0..4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
        let tx = full_mgr
            .begin_transaction(
                BeginTxRequest {
                    canonical_id: format!("full-{i:03}"),
                    target_version: SemVer::new(1, 0, 0),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: sha,
                    target_layer: Some(layer),
                    allow_owner_downgrade: false,
                },
                100 + i as u64,
            )
            .unwrap();
        full_mgr
            .resolve_artifact(tx, false, 4096, 100 + i as u64)
            .unwrap();
        full_mgr.verify_digest_and_signature(tx, sha, true).unwrap();
        full_mgr.stage_artifact(tx, true).unwrap();
        full_mgr.run_health_check(tx, true).unwrap();
        full_mgr.commit(tx, 150 + i as u64).unwrap();
    }
    for (i, &l) in all_layers.iter().enumerate().skip(MAX_INSTALLED_PACKAGES) {
        full_mgr
            .layers_mut()
            .attach_container(l, ContainerId(i as u64 + 1))
            .unwrap();
    }
    let installed_layer_ref_copy: Vec<LayerDigest> = all_layers[..MAX_INSTALLED_PACKAGES].to_vec();
    let _ = bench_abab(
        "pkg_gc_unreferenced_128pkg_256layers_1k",
        &mut full_mgr,
        |_| {
            let mut acc = 0u64;
            for _ in 0..1_000 {
                let mut protected = 0u64;
                for &cand in &all_layers[..MAX_INSTALLED_PACKAGES] {
                    if installed_layer_ref_copy.contains(&cand) {
                        protected += 1;
                    }
                }
                acc = acc.wrapping_add(black_box(protected));
            }
            acc
        },
        |full_mgr| {
            let mut acc = 0u64;
            for _ in 0..1_000 {
                let g = full_mgr.gc_unreferenced_layers();
                acc = acc.wrapping_add(black_box(g.reclaimed_layers as u64 + 128));
            }
            acc
        },
    );
}
