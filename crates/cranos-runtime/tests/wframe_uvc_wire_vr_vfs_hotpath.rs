use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::crandesk_wire::{
    CRANOS_CAPS, CandidateV4, CodecMode, DiscoveryAnswer, InputAction, KIND_DISC_PEERS_ANSWER,
    KIND_TILE, MAGIC, PROTOCOL_VERSION, PathKind, PeerHintV4, TILE_FLAG_FRAME_END, TILE_HEADER_LEN,
    TileEncoding, TileReceiver, WireKey, decode_discovery_answer, decode_discovery_answer_into,
    decode_peers_answer, decode_peers_answer_into, encode_client_hello, encode_client_hello_into,
    encode_discovery_answer, encode_discovery_answer_into, encode_input_datagram,
    encode_input_datagram_into, encode_pong, encode_pong_into, encode_reliable_input,
    encode_reliable_input_into, encode_viewport_size, encode_viewport_size_into,
    parse_android_shell_launch_output, parse_android_shell_launch_output_ref,
};
use cranos_runtime::intent::{
    IntentBinding, IntentCatalog, IntentResolution, IntentScratch, IntentTarget, IntentVerb,
    KeptOpen, MediaType, NativeHandler, describe_binary_preview, describe_binary_preview_into,
    resolve_intent_for_kind, resolve_intent_for_kind_into, sanitize_open_filename,
    sanitize_open_filename_into,
};
use cranos_runtime::linux_app::parse as parse_catalog;
use cranos_runtime::trash_retention_policy::{
    PrunePlan, RestoreDecision, TrashEngine, TrashError, TrashPrincipal, VolumeId,
    VolumePolicySpec, is_protected_system_path, run_selftest as trash_run_selftest,
};
use cranos_runtime::url_scheme_router::{
    ContainerGroupLabel, HostSuffixPattern, MAX_ROUTE_RULES, SchemeName, SchemeRouteRule,
    UrlCaller, UrlDenyReason, UrlRouteTarget, UrlRouterPolicy, UrlSchemeRouter, decode_policy,
    decode_policy_into,
};
use cranos_runtime::usb_serial::{
    FtdiVariant, LineCoding, ModemLines, Parity, SerialChipset, StopBits, UsbControlFrame,
    UsbSerialEndpoint, UsbSerialPortDesc, build_line_config_sequence,
    build_line_config_sequence_into, cdc_set_line_coding, cdc_set_line_coding_frame,
    cp210x_set_baudrate, cp210x_set_baudrate_frame, ftdi_decode_baud_rate, ftdi_encode_rx_packet,
    ftdi_encode_rx_packet_into,
};
use cranos_runtime::usb_uvc::{
    FrameLeasePool, UVC_DEFAULT_LEASE_SLOTS, UVC_MAX_FRAME_BYTES, UvcConfigSpec, UvcFormatDesc,
    UvcFrameDesc, UvcFrameReassembler, UvcPixelFormat, UvcReplayDevice, UvcTransferMode,
    UvcVersion, build_uvc_config_descriptor, build_uvc_config_descriptor_into, packetize_uvc_frame,
    packetize_uvc_frame_into, parse_uvc_config, visit_uvc_packets_with_scratch,
};
use cranos_runtime::vfs_bridge::{
    ContainerMount, DynamicGrant, MountMode, VfsDirEntry, pack_readdir_page,
    pack_readdir_page_into, parse_host_path, resolve_scoped_access, resolve_scoped_access_into,
    sanitize_grant_display_name, sanitize_grant_display_name_into, unpack_readdir_page,
    unpack_readdir_page_into, unpack_readdir_page_refs_into, visit_readdir_page_refs,
};
use cranos_runtime::vr_spatial_workspace::{
    EyeHeightProfile, HostTransport, SpatialPose, SpatialQuat, SpatialVec3, VrSpatialWorkspace,
    WorkspaceError,
};
use cranos_runtime::vr_stream_policy::{PlayspaceMode, VrPlayspaceCalibration};
use cranos_runtime::wifi::frame::{
    CIPHER_CCMP_128, FC_FROM_DS, FC_SUBTYPE_BEACON, FC_SUBTYPE_QOS_DATA, FC_TYPE_DATA,
    FC_TYPE_MGMT, LLC_SNAP_HDR, RsnInfo, ScanTable, build_assoc_req, build_assoc_req_into,
    build_auth_req, build_auth_req_into, build_deauth, build_deauth_into, decap_80211_data_to_eth,
    decap_80211_data_to_eth_frames, decap_80211_data_to_eth_frames_into,
    decap_80211_data_to_eth_into, encap_eth_to_80211_data, encap_eth_to_80211_data_into,
    encap_eth_to_80211_qos_data, encap_eth_to_80211_qos_data_into, parse_beacon_or_probe,
    visit_decap_80211_data_to_eth_refs,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn record_alloc(is_realloc: bool, bytes: usize) {
    let _ = TRACK_ALLOCS.try_with(|active| {
        if active.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            if is_realloc {
                let _ = REALLOC_COUNT.try_with(|r| r.set(r.get() + 1));
            }
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + bytes));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(false, layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(false, layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(true, new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|r| r.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    let out = f();
    TRACK_ALLOCS.with(|a| a.set(false));
    (
        out,
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

fn sample_beacon(bssid: [u8; 6], ssid: &str) -> Vec<u8> {
    let rsn = RsnInfo::build_sta_wpa2_ie(CIPHER_CCMP_128);
    let mut f = Vec::new();
    f.extend_from_slice(&(FC_TYPE_MGMT | FC_SUBTYPE_BEACON).to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&[0xFF; 6]);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&0u64.to_le_bytes());
    f.extend_from_slice(&100u16.to_le_bytes());
    f.extend_from_slice(&0x0411u16.to_le_bytes());
    f.push(0);
    f.push(ssid.len() as u8);
    f.extend_from_slice(ssid.as_bytes());
    f.push(1);
    f.push(8);
    f.extend_from_slice(&[0x8C, 0x12, 0x98, 0x24, 0xB0, 0x48, 0x60, 0x6C]);
    f.push(61);
    f.push(22);
    f.push(36);
    f.extend_from_slice(&[0u8; 21]);
    f.extend_from_slice(&rsn);
    f
}

fn sample_qos_80211_frame(sta: [u8; 6], bssid: [u8; 6], peer: [u8; 6], payload: &[u8]) -> Vec<u8> {
    let mut f = Vec::with_capacity(34 + payload.len());
    f.extend_from_slice(&(FC_TYPE_DATA | FC_SUBTYPE_QOS_DATA | FC_FROM_DS).to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&sta);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&peer);
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&LLC_SNAP_HDR);
    f.extend_from_slice(&0x0800u16.to_be_bytes());
    f.extend_from_slice(payload);
    f
}

fn sample_amsdu_frame(sta: [u8; 6], bssid: [u8; 6], peer: [u8; 6]) -> Vec<u8> {
    let mut amsdu = Vec::new();
    amsdu.extend_from_slice(&(FC_TYPE_DATA | FC_SUBTYPE_QOS_DATA | FC_FROM_DS).to_le_bytes());
    amsdu.extend_from_slice(&0u16.to_le_bytes());
    amsdu.extend_from_slice(&sta);
    amsdu.extend_from_slice(&bssid);
    amsdu.extend_from_slice(&bssid);
    amsdu.extend_from_slice(&0u16.to_le_bytes());
    amsdu.extend_from_slice(&0x0080u16.to_le_bytes());
    for (p, pad) in [
        (b"sub1".as_slice(), true),
        (b"subframe-two".as_slice(), false),
    ] {
        let msdu_len = (8 + p.len()) as u16;
        amsdu.extend_from_slice(&sta);
        amsdu.extend_from_slice(&peer);
        amsdu.extend_from_slice(&msdu_len.to_be_bytes());
        amsdu.extend_from_slice(&LLC_SNAP_HDR);
        amsdu.extend_from_slice(&0x0800u16.to_be_bytes());
        amsdu.extend_from_slice(p);
        if pad {
            let rem = (14 + msdu_len as usize) % 4;
            if rem != 0 {
                amsdu.resize(amsdu.len() + (4 - rem), 0);
            }
        }
    }
    amsdu
}

fn sample_uvc_cfg() -> Vec<u8> {
    let fmts = vec![
        UvcFormatDesc {
            format_index: 1,
            pixel_format: UvcPixelFormat::Yuy2,
            default_frame_index: 1,
            frames: vec![UvcFrameDesc {
                frame_index: 1,
                width: 320,
                height: 180,
                default_interval_100ns: 333_333,
                max_frame_bytes: 320 * 180 * 2,
            }],
        },
        UvcFormatDesc {
            format_index: 2,
            pixel_format: UvcPixelFormat::Mjpeg,
            default_frame_index: 1,
            frames: vec![UvcFrameDesc {
                frame_index: 1,
                width: 640,
                height: 480,
                default_interval_100ns: 333_333,
                max_frame_bytes: 64 * 1024,
            }],
        },
    ];
    build_uvc_config_descriptor(
        &UvcConfigSpec {
            version: UvcVersion::V1_5,
            vc_iface: 0,
            vs_iface: 1,
            ep_addr: 0x81,
            mode: UvcTransferMode::Bulk,
            max_packet_size: 512,
            clock_hz: 48_000_000,
        },
        &fmts,
    )
}

#[test]
fn bit_exact_parity_across_all_ten_modules() {
    // 1. wifi::frame parity (encap, decap, A-MSDU, mgmt, RSN, ScanTable)
    let bssid = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x01];
    let sta = [0x02, 0x00, 0x00, 0x00, 0x00, 0x42];
    let peer = [0x02, 0x00, 0x00, 0x00, 0x00, 0x99];
    let mut eth_pkt = Vec::with_capacity(128);
    eth_pkt.extend_from_slice(&peer);
    eth_pkt.extend_from_slice(&sta);
    eth_pkt.extend_from_slice(&0x0800u16.to_be_bytes());
    eth_pkt.extend_from_slice(b"cranos-wifi-payload-123456");

    let mut scratch = Vec::new();
    let expected_qos = encap_eth_to_80211_qos_data(bssid, &eth_pkt, 77, 3, true).unwrap();
    encap_eth_to_80211_qos_data_into(bssid, &eth_pkt, 77, 3, true, &mut scratch).unwrap();
    assert_eq!(scratch, expected_qos);

    let expected_non_qos = encap_eth_to_80211_data(bssid, &eth_pkt, 78, false).unwrap();
    encap_eth_to_80211_data_into(bssid, &eth_pkt, 78, false, &mut scratch).unwrap();
    assert_eq!(scratch, expected_non_qos);

    let rx_dot11 = sample_qos_80211_frame(sta, bssid, peer, &eth_pkt[14..]);
    let expected_decap = decap_80211_data_to_eth(&rx_dot11).unwrap();
    decap_80211_data_to_eth_into(&rx_dot11, &mut scratch).unwrap();
    assert_eq!(scratch, expected_decap);

    let mut visited = Vec::new();
    assert_eq!(
        visit_decap_80211_data_to_eth_refs(&rx_dot11, |r| {
            let mut tmp = Vec::new();
            r.write_into(&mut tmp);
            visited.push(tmp);
        }),
        1
    );
    assert_eq!(visited, vec![expected_decap]);

    let amsdu = sample_amsdu_frame(sta, bssid, peer);
    let expected_amsdu = decap_80211_data_to_eth_frames(&amsdu);
    let mut amsdu_out = Vec::new();
    let mut amsdu_spare = Vec::new();
    decap_80211_data_to_eth_frames_into(&amsdu, &mut amsdu_out, &mut amsdu_spare);
    assert_eq!(amsdu_out, expected_amsdu);
    assert!(decap_80211_data_to_eth(&amsdu).is_none());

    let rsn_expected = RsnInfo::build_sta_wpa2_ie(CIPHER_CCMP_128);
    RsnInfo::write_sta_wpa2_ie_into(CIPHER_CCMP_128, &mut scratch);
    assert_eq!(scratch, rsn_expected);

    build_auth_req_into(bssid, sta, 11, &mut scratch);
    assert_eq!(scratch, build_auth_req(bssid, sta, 11));
    build_deauth_into(bssid, sta, 12, 3, &mut scratch);
    assert_eq!(scratch, build_deauth(bssid, sta, 12, 3));

    let beacon = sample_beacon([0x02, 1, 2, 3, 4, 5], "Parity5G");
    let info = parse_beacon_or_probe(&beacon, 5180, -45, 999).unwrap();
    build_assoc_req_into(&info, sta, 13, Some(&rsn_expected), &mut scratch);
    assert_eq!(
        scratch,
        build_assoc_req(&info, sta, 13, Some(&rsn_expected))
    );

    let mut scan_ref = ScanTable::new();
    let mut scan_fast = ScanTable::new();
    for idx in 0..70u8 {
        let mut mac = [0x02, 0, 0, 0, 0, idx];
        if idx >= 66 {
            mac[5] = idx - 66;
        }
        let b = sample_beacon(mac, &format!("Net-{idx:02}"));
        let rssi = -90 + ((idx % 40) as i8);
        let parsed = parse_beacon_or_probe(&b, 5180, rssi, u64::from(idx)).unwrap();
        scan_ref.upsert(parsed);
        scan_fast
            .upsert_beacon(&b, 5180, rssi, u64::from(idx))
            .unwrap();
    }
    assert_eq!(scan_fast.entries(), scan_ref.entries());

    // 2. usb_uvc parity
    let uvc_spec = UvcConfigSpec {
        version: UvcVersion::V1_5,
        vc_iface: 0,
        vs_iface: 1,
        ep_addr: 0x81,
        mode: UvcTransferMode::Isochronous,
        max_packet_size: 1024,
        clock_hz: 24_000_000,
    };
    let fmts = [UvcFormatDesc {
        format_index: 1,
        pixel_format: UvcPixelFormat::Yuy2,
        default_frame_index: 1,
        frames: vec![UvcFrameDesc {
            frame_index: 1,
            width: 160,
            height: 120,
            default_interval_100ns: 333_333,
            max_frame_bytes: 160 * 120 * 2,
        }],
    }];
    let cfg_expected = build_uvc_config_descriptor(&uvc_spec, &fmts);
    build_uvc_config_descriptor_into(&uvc_spec, &fmts, &mut scratch);
    assert_eq!(scratch, cfg_expected);
    assert!(parse_uvc_config(&scratch).is_ok());

    let yuy2 = vec![0x5Au8; 5120];
    let pkts_expected = packetize_uvc_frame(&yuy2, 512, true, Some(1000), Some((2000, 3)));
    let mut pkts_out = Vec::new();
    let mut pkts_spare = Vec::new();
    packetize_uvc_frame_into(
        &yuy2,
        512,
        true,
        Some(1000),
        Some((2000, 3)),
        &mut pkts_out,
        &mut pkts_spare,
    );
    assert_eq!(pkts_out, pkts_expected);
    let mut pkts_vis = Vec::new();
    let mut pkt_scratch = Vec::new();
    visit_uvc_packets_with_scratch(
        &yuy2,
        512,
        true,
        Some(1000),
        Some((2000, 3)),
        &mut pkt_scratch,
        |p| pkts_vis.push(p.to_vec()),
    );
    assert_eq!(pkts_vis, pkts_expected);

    // 3. usb_serial::protocol parity (all chipsets + all 8 FTDI sub-int codes)
    let coding = LineCoding {
        baud_rate: 921_600,
        data_bits: 8,
        parity: Parity::Even,
        stop_bits: StopBits::Two,
        modem: ModemLines {
            dtr: true,
            rts: false,
        },
    };
    for chipset in [
        SerialChipset::CdcAcm,
        SerialChipset::Ftdi(FtdiVariant::Ft232h),
        SerialChipset::Ftdi(FtdiVariant::Ft232r),
        SerialChipset::Cp210x,
    ] {
        let port = UsbSerialPortDesc {
            port_index: 0,
            chipset,
            control_interface: 0,
            data_interface: 1,
            device_interface_count: 2,
            bulk_in: UsbSerialEndpoint {
                ep_addr: 0x81,
                max_packet_size: 512,
                interval: 0,
            },
            bulk_out: UsbSerialEndpoint {
                ep_addr: 0x02,
                max_packet_size: 512,
                interval: 0,
            },
            interrupt_in: None,
            acm_capabilities: 0,
            union_verified: true,
        };
        for reset in [false, true] {
            let seq = build_line_config_sequence(&port, &coding, reset).unwrap();
            let mut frames = [UsbControlFrame::empty(); 4];
            let n = build_line_config_sequence_into(&port, &coding, reset, &mut frames).unwrap();
            assert_eq!(seq.len(), n);
            for (op, frame) in seq.iter().zip(frames[..n].iter()) {
                assert_eq!(*op, frame.to_usb_control_op());
            }
        }
    }
    assert_eq!(
        cdc_set_line_coding_frame(2, &coding)
            .unwrap()
            .to_usb_control_op(),
        cdc_set_line_coding(2, &coding).unwrap()
    );
    assert_eq!(
        cp210x_set_baudrate_frame(1, 115_200)
            .unwrap()
            .to_usb_control_op(),
        cp210x_set_baudrate(1, 115_200).unwrap()
    );
    for code in 0..8u16 {
        let dec = ftdi_decode_baud_rate(FtdiVariant::Ft232h, 0x0010 | (code << 14), 0x0200, 0);
        assert!(dec > 0);
    }
    ftdi_encode_rx_packet_into(0x11, 0x60, b"uart-bytes", &mut scratch);
    assert_eq!(scratch, ftdi_encode_rx_packet(0x11, 0x60, b"uart-bytes"));

    // 4. crandesk_wire parity
    let ans = encode_discovery_answer(99, [192, 168, 1, 20], 9970, [7; 8], "CranOS");
    encode_discovery_answer_into(99, [192, 168, 1, 20], 9970, [7; 8], "CranOS", &mut scratch);
    assert_eq!(scratch, ans);
    let mut ans_out = DiscoveryAnswer {
        port: 0,
        fingerprint: [0; 8],
        caps: 0,
        name: String::new(),
        candidates_v4: Vec::new(),
    };
    assert!(decode_discovery_answer_into(&ans, 99, &mut ans_out));
    assert_eq!(ans_out, decode_discovery_answer(&ans, 99).unwrap());

    let act = InputAction::Key {
        key: WireKey::Char(b'z'),
        pressed: true,
        modifiers: 2,
    };
    encode_input_datagram_into(15, 9999, &act, &mut scratch);
    assert_eq!(scratch, encode_input_datagram(15, 9999, &act));
    encode_reliable_input_into(15, 9999, &act, &mut scratch);
    assert_eq!(scratch, encode_reliable_input(15, 9999, &act));
    encode_pong_into(5, 1, 2, 3, &mut scratch);
    assert_eq!(scratch, encode_pong(5, 1, 2, 3));
    encode_viewport_size_into(1920, 1080, &mut scratch);
    assert_eq!(scratch, encode_viewport_size(1920, 1080));
    let cand = [CandidateV4 {
        ip: [100, 64, 0, 2],
        port: 9970,
        kind: PathKind::Tailscale,
    }];
    encode_client_hello_into(
        "CranOS",
        CRANOS_CAPS,
        &cand,
        CodecMode::Tiles,
        60,
        10_000_000,
        &[0xAB; 32],
        &mut scratch,
    );
    assert_eq!(
        scratch,
        encode_client_hello(
            "CranOS",
            CRANOS_CAPS,
            &cand,
            CodecMode::Tiles,
            60,
            10_000_000,
            &[0xAB; 32]
        )
    );

    let mut peers_pkt = Vec::new();
    peers_pkt.extend_from_slice(&MAGIC);
    peers_pkt.push(KIND_DISC_PEERS_ANSWER);
    peers_pkt.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    peers_pkt.extend_from_slice(&42u64.to_le_bytes());
    peers_pkt.push(1);
    peers_pkt.push(4);
    peers_pkt.extend_from_slice(&9970u16.to_le_bytes());
    peers_pkt.extend_from_slice(&[192, 168, 1, 55]);
    let mut hints_out: Vec<PeerHintV4> = Vec::new();
    assert!(decode_peers_answer_into(&peers_pkt, 42, &mut hints_out));
    assert_eq!(hints_out, decode_peers_answer(&peers_pkt, 42).unwrap());

    assert_eq!(
        parse_android_shell_launch_output_ref("CRANDESK_ANDROID_OK:Pixel 9:192.168.1.9\n")
            .map(|(m, ip)| (String::from(m), ip)),
        parse_android_shell_launch_output("CRANDESK_ANDROID_OK:Pixel 9:192.168.1.9\n")
            .map_err(|_| "")
    );

    // 5. vr_spatial_workspace + vr_stream_policy::calibration parity
    let mut cal = VrPlayspaceCalibration::default();
    let full = cal.apply_head_floor_reading(PlayspaceMode::Standing, 200, 0);
    let mut warn_buf = String::new();
    let compact =
        cal.apply_head_floor_reading_into(PlayspaceMode::Standing, 200, 0, Some(&mut warn_buf));
    assert_eq!(
        (
            compact.effective_eye_height_mm,
            compact.floor_y_mm,
            compact.guard_triggered,
            compact.error
        ),
        (
            full.effective_eye_height_mm,
            full.floor_y_mm,
            full.guard_triggered,
            full.error
        )
    );
    assert_eq!(full.warning.as_deref(), Some(warn_buf.as_str()));

    // 6. vfs_bridge parity
    let entries = vec![
        VfsDirEntry {
            name: String::from("a.txt"),
            is_dir: false,
            size: 12,
        },
        VfsDirEntry {
            name: String::from("WIFI.KEY"),
            is_dir: false,
            size: 64,
        },
        VfsDirEntry {
            name: String::from("sub"),
            is_dir: true,
            size: 0,
        },
    ];
    let (packed, cursor) = pack_readdir_page(&entries, 0, 1024);
    let mut packed_buf = Vec::new();
    assert_eq!(
        pack_readdir_page_into(&entries, 0, 1024, &mut packed_buf),
        cursor
    );
    assert_eq!(packed_buf, packed);
    let unpacked = unpack_readdir_page(&packed).unwrap();
    let mut unpacked_out = Vec::new();
    let mut unpacked_spare = Vec::new();
    unpack_readdir_page_into(&packed, &mut unpacked_out, &mut unpacked_spare).unwrap();
    assert_eq!(unpacked_out, unpacked);
    let mut refs = Vec::new();
    unpack_readdir_page_refs_into(&packed, &mut refs).unwrap();
    assert_eq!(
        refs.iter()
            .map(|r| VfsDirEntry {
                name: String::from(r.name),
                is_dir: r.is_dir,
                size: r.size,
            })
            .collect::<Vec<_>>(),
        unpacked
    );

    let mut name_buf = String::new();
    for raw in [
        "/ntfs0/..hidden file...",
        "/ntfs0/ . .a . ",
        "/ntfs0/",
        "/vol0/Folder/",
    ] {
        for is_dir in [false, true] {
            sanitize_grant_display_name_into(raw, is_dir, &mut name_buf);
            assert_eq!(name_buf, sanitize_grant_display_name(raw, is_dir));
        }
    }

    // 7. intent parity
    let catalog = parse_catalog(
        b"venus chrome+web+render=venus Chrome\n\
          music audacious Audacious\n",
    )
    .unwrap();
    let mut intent_scratch = IntentScratch::new();
    let mut res_into = IntentResolution {
        media: MediaType::Binary,
        verb: IntentVerb::View,
        default: IntentTarget::Native(NativeHandler::FilesPreview),
        is_user_override: false,
        candidates: Vec::new(),
    };
    let cat = IntentCatalog {
        bindings: &[],
        catalog: &catalog,
        programs: &[],
    };
    for p in ["/a.txt", "/b.png", "/c.flac", "/d.pdf", "/e.rs"] {
        let expected = resolve_intent_for_kind(p, false, None, None, &[], &catalog, &[]);
        resolve_intent_for_kind_into(
            p,
            false,
            None,
            None,
            cat,
            &mut intent_scratch,
            &mut res_into,
        );
        assert_eq!(res_into, expected);
    }
    let kept = KeptOpen::file("budget.ods");
    let mut lost_buf = String::new();
    kept.lost_text_into("LibreOffice", &mut lost_buf);
    assert_eq!(lost_buf, kept.lost_text("LibreOffice"));
    let mut prev_buf = String::new();
    let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x20\x00\x00\x00\x20\x08\x06\x00\x00\x00extra";
    describe_binary_preview_into("/a.png", MediaType::ImagePng, 1024, png, &mut prev_buf);
    assert_eq!(
        prev_buf,
        describe_binary_preview("/a.png", MediaType::ImagePng, 1024, png)
    );

    // 8. url_scheme_router parity
    let mut router = UrlSchemeRouter::default();
    let https = SchemeName::parse("https").unwrap();
    let grp = ContainerGroupLabel::parse("work").unwrap();
    for rid in 1..=8u32 {
        router
            .register_route(SchemeRouteRule {
                rule_id: rid,
                scheme: https,
                host_suffix: Some(HostSuffixPattern::parse(&format!(".d{rid}.example")).unwrap()),
                target: UrlRouteTarget::ContainerGroup(grp),
                is_external_network: true,
                force_owner_confirm: false,
            })
            .unwrap();
    }
    let enc_str = router.encode_policy();
    let mut scratch_bytes = Vec::new();
    let mut out_str = String::new();
    router.encode_policy_into(&mut scratch_bytes, &mut out_str);
    assert_eq!(out_str, enc_str);
    let mut out_bytes = Vec::new();
    router.encode_policy_bytes_into(&mut out_bytes);
    assert_eq!(out_bytes, enc_str.as_bytes());
    let dec = decode_policy(&enc_str).unwrap();
    let mut rules_buf = Vec::new();
    let pol = decode_policy_into(&enc_str, &mut rules_buf).unwrap();
    assert_eq!(pol, dec.policy);
    assert_eq!(rules_buf, dec.rules);

    // 9. trash_retention_policy parity
    assert!(trash_run_selftest().ok);
    let mut trash = TrashEngine::new();
    let v1 = VolumeId(1);
    trash
        .register_volume(VolumePolicySpec::writable(v1))
        .unwrap();
    let mut plan = PrunePlan::default();
    let eid = trash
        .move_to_trash_into(
            TrashPrincipal::Container(3),
            v1,
            "/work//report.pdf",
            512,
            1_000,
            [0x11; 32],
            &mut plan,
        )
        .unwrap();
    let mut restore_path = String::new();
    assert_eq!(
        trash.plan_restore_into(
            TrashPrincipal::Container(3),
            eid,
            v1,
            true,
            &mut restore_path
        ),
        Ok((v1, true))
    );
    assert_eq!(
        trash.plan_restore(TrashPrincipal::Container(3), eid, v1, true),
        Ok(RestoreDecision::RestoreWithSuffix {
            volume_id: v1,
            restored_path: restore_path,
        })
    );
    let mut json_buf = String::new();
    let rep = trash_run_selftest();
    rep.write_json_into(&mut json_buf);
    assert_eq!(json_buf, rep.to_json());
}

#[test]
fn zero_alloc_steady_state_all_ten_modules() {
    // 1. wifi::frame
    let bssid = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x01];
    let sta = [0x02, 0, 0, 0, 0, 0x42];
    let peer = [0x02, 0, 0, 0, 0, 0x99];
    let mut eth_pkt = vec![0x5Au8; 256];
    eth_pkt[0..6].copy_from_slice(&peer);
    eth_pkt[6..12].copy_from_slice(&sta);
    eth_pkt[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    let rx_dot11 = sample_qos_80211_frame(sta, bssid, peer, &eth_pkt[14..]);
    let amsdu = sample_amsdu_frame(sta, bssid, peer);
    let beacon = sample_beacon(bssid, "ZeroAllocWifi");
    let mut wifi_buf = Vec::with_capacity(512);
    let mut amsdu_out = Vec::with_capacity(4);
    let mut amsdu_spare: Vec<Vec<u8>> = (0..4).map(|_| Vec::with_capacity(256)).collect();
    let mut scan = ScanTable::new();
    scan.upsert_beacon(&beacon, 5180, -42, 1).unwrap();
    let (_, a1, r1, b1) = measure_allocs(|| {
        for i in 0..500u64 {
            encap_eth_to_80211_qos_data_into(bssid, &eth_pkt, i as u16, 0, true, &mut wifi_buf)
                .unwrap();
            decap_80211_data_to_eth_into(&rx_dot11, &mut wifi_buf).unwrap();
            decap_80211_data_to_eth_frames_into(&amsdu, &mut amsdu_out, &mut amsdu_spare);
            scan.upsert_beacon(&beacon, 5180, -40 - ((i & 7) as i8), i)
                .unwrap();
        }
    });
    assert_eq!((a1, r1, b1), (0, 0, 0), "wifi::frame leaked allocs");

    // 2. usb_uvc (packetize + reassemble + FrameLeasePool reuse + config build + UvcReplayDevice ep0 control)
    let uvc_cfg = sample_uvc_cfg();
    let (mut dev, handle, _) = UvcReplayDevice::new(0x046D, 0x0825, 1, uvc_cfg).unwrap();
    let yuy2 = vec![0x77u8; 64 * 32 * 2];
    let mut reasm = UvcFrameReassembler::new(UvcPixelFormat::Yuy2, 64, 32, yuy2.len()).unwrap();
    let mut pool = FrameLeasePool::new(UVC_DEFAULT_LEASE_SLOTS, UVC_MAX_FRAME_BYTES).unwrap();
    let mut pkt_scratch = Vec::with_capacity(1024);
    let mut uvc_cfg_buf = Vec::with_capacity(512);
    let mut uvc_pkts = Vec::with_capacity(32);
    let mut uvc_spare: Vec<Vec<u8>> = (0..32).map(|_| Vec::with_capacity(1024)).collect();
    let fmts = dev.parsed_uvc.formats.clone();
    let spec = UvcConfigSpec {
        version: UvcVersion::V1_5,
        vc_iface: 0,
        vs_iface: 1,
        ep_addr: 0x81,
        mode: UvcTransferMode::Bulk,
        max_packet_size: 512,
        clock_hz: 48_000_000,
    };
    let mut get_desc_buf = [0u8; 9];
    // Warm up reassembler + pool buffers for 2 full cycles so both ping-pong buffers hold capacity.
    for w in 0..4usize {
        visit_uvc_packets_with_scratch(
            &yuy2,
            512,
            (w & 1) == 0,
            None,
            None,
            &mut pkt_scratch,
            |p| {
                if let Ok(Some(l)) = reasm.push_packet_into_pool(p, &mut pool, 1, 1) {
                    pool.release(l.id).unwrap();
                }
            },
        );
    }
    let (_, a2, r2, b2) = measure_allocs(|| {
        for i in 0..200usize {
            build_uvc_config_descriptor_into(&spec, &fmts, &mut uvc_cfg_buf);
            packetize_uvc_frame_into(
                &yuy2,
                512,
                (i & 1) == 0,
                None,
                None,
                &mut uvc_pkts,
                &mut uvc_spare,
            );
            visit_uvc_packets_with_scratch(
                &yuy2,
                512,
                (i & 1) == 0,
                None,
                None,
                &mut pkt_scratch,
                |p| {
                    if let Ok(Some(l)) = reasm.push_packet_into_pool(p, &mut pool, 1, 1) {
                        pool.release(l.id).unwrap();
                    }
                },
            );
            let _ = cranos_runtime::usb_uvc::MediatedUsbHost::usb_control(
                &mut dev,
                handle,
                [0x80, 6, 0, 2, 0, 0, 9, 0],
                &[],
                &mut get_desc_buf,
            )
            .unwrap();
        }
    });
    assert_eq!((a2, r2, b2), (0, 0, 0), "usb_uvc leaked allocs");

    // 3. usb_serial::protocol
    let port = UsbSerialPortDesc {
        port_index: 0,
        chipset: SerialChipset::Ftdi(FtdiVariant::Ft232h),
        control_interface: 0,
        data_interface: 0,
        device_interface_count: 1,
        bulk_in: UsbSerialEndpoint {
            ep_addr: 0x81,
            max_packet_size: 512,
            interval: 0,
        },
        bulk_out: UsbSerialEndpoint {
            ep_addr: 0x02,
            max_packet_size: 512,
            interval: 0,
        },
        interrupt_in: None,
        acm_capabilities: 0,
        union_verified: false,
    };
    let coding = LineCoding::default_115200_8n1();
    let mut serial_frames = [UsbControlFrame::empty(); 4];
    let mut rx_buf = Vec::with_capacity(512);
    let (_, a3, r3, b3) = measure_allocs(|| {
        for _ in 0..1000 {
            let n =
                build_line_config_sequence_into(&port, &coding, true, &mut serial_frames).unwrap();
            black_box(n);
            ftdi_encode_rx_packet_into(0x01, 0x60, b"hello serial", &mut rx_buf);
            black_box(ftdi_decode_baud_rate(
                FtdiVariant::Ft232h,
                0x001A,
                0x0200,
                0,
            ));
        }
    });
    assert_eq!((a3, r3, b3), (0, 0, 0), "usb_serial leaked allocs");

    // 4. crandesk_wire
    let tile_bgra = vec![0x33u8; 32 * 32 * 4];
    let tile_lz4 = lz4_flex::block::compress(&tile_bgra);
    let split = tile_lz4.len() / 2;
    let mk_frag = |seq: u32, off: usize, slice: &[u8], flags: u8| {
        let mut p = vec![0u8; TILE_HEADER_LEN + slice.len()];
        p[0] = KIND_TILE;
        p[1] = flags;
        p[2] = TileEncoding::Lz4Bgra as u8;
        p[4..8].copy_from_slice(&seq.to_le_bytes());
        p[8..10].copy_from_slice(&64u16.to_le_bytes());
        p[10..12].copy_from_slice(&64u16.to_le_bytes());
        p[12..14].copy_from_slice(&0u16.to_le_bytes());
        p[14..16].copy_from_slice(&0u16.to_le_bytes());
        p[16..18].copy_from_slice(&32u16.to_le_bytes());
        p[18..20].copy_from_slice(&32u16.to_le_bytes());
        p[20..24].copy_from_slice(&(tile_lz4.len() as u32).to_le_bytes());
        p[24..28].copy_from_slice(&(off as u32).to_le_bytes());
        p[TILE_HEADER_LEN..].copy_from_slice(slice);
        p
    };
    let mut rx = TileReceiver::new();
    let f0 = mk_frag(1, 0, &tile_lz4[..split], 0);
    let f1 = mk_frag(1, split, &tile_lz4[split..], TILE_FLAG_FRAME_END);
    rx.push_tile_datagram(&f0).unwrap();
    rx.push_tile_datagram(&f1).unwrap();
    let mut wire_buf = Vec::with_capacity(256);
    let mut disc_ans = DiscoveryAnswer {
        port: 0,
        fingerprint: [0; 8],
        caps: 0,
        name: String::with_capacity(64),
        candidates_v4: Vec::with_capacity(8),
    };
    let cand = [CandidateV4 {
        ip: [192, 168, 1, 20],
        port: 9970,
        kind: PathKind::Lan,
    }];
    let mut pkt0 = mk_frag(1, 0, &tile_lz4[..split], 0);
    let mut pkt1 = mk_frag(1, split, &tile_lz4[split..], TILE_FLAG_FRAME_END);
    encode_discovery_answer_into(5, [192, 168, 1, 2], 9970, [1; 8], "Host", &mut wire_buf);
    let ans_sample = wire_buf.clone();
    let (_, a4, r4, b4) = measure_allocs(|| {
        for seq in 2..=300u32 {
            pkt0[4..8].copy_from_slice(&seq.to_le_bytes());
            pkt1[4..8].copy_from_slice(&seq.to_le_bytes());
            rx.push_tile_datagram(&pkt0).unwrap();
            rx.push_tile_datagram(&pkt1).unwrap();
            encode_input_datagram_into(
                seq,
                u64::from(seq),
                &InputAction::PointerMoveAbs { x: 0.2, y: 0.3 },
                &mut wire_buf,
            );
            encode_client_hello_into(
                "CranOS",
                CRANOS_CAPS,
                &cand,
                CodecMode::Tiles,
                120,
                10_000_000,
                &[1; 32],
                &mut wire_buf,
            );
            encode_discovery_answer_into(5, [192, 168, 1, 2], 9970, [1; 8], "Host", &mut wire_buf);
            assert!(decode_discovery_answer_into(&ans_sample, 5, &mut disc_ans));
        }
    });
    assert_eq!((a4, r4, b4), (0, 0, 0), "crandesk_wire leaked allocs");

    // 5. vr_spatial_workspace
    let mut ws = VrSpatialWorkspace::new(EyeHeightProfile::Seated).unwrap();
    let h1 = ws
        .register_host("local", "Local", HostTransport::LocalCranOs, [1920, 1080])
        .unwrap();
    let wid = ws.lift_window(h1, 1, None, "Win", [1280, 720]).unwrap();
    let base_pose = ws.panel(wid).unwrap().pose;
    ws.reposition_panel(wid, base_pose).unwrap();
    let (_, a5, r5, b5) = measure_allocs(|| {
        for i in 0..500u32 {
            let mut p = base_pose;
            p.position.x = (i as f32) * 0.001;
            ws.reposition_panel(wid, p).unwrap();
            black_box(ws.raycast_nearest(
                SpatialVec3::new(0.0, 1.2, 0.0),
                SpatialVec3::new(0.0, 0.0, -1.0),
                5.0,
            ));
        }
    });
    assert_eq!(
        (a5, r5, b5),
        (0, 0, 0),
        "vr_spatial_workspace leaked allocs"
    );

    // 6. vr_stream_policy::calibration
    let mut cal = VrPlayspaceCalibration::default();
    let (_, a6, r6, b6) = measure_allocs(|| {
        for i in 0..1000i32 {
            let r = cal.apply_head_floor_reading_into(
                PlayspaceMode::Standing,
                (i & 1) * 200 + 100,
                0,
                None,
            );
            black_box(r);
        }
    });
    assert_eq!((a6, r6, b6), (0, 0, 0), "vr_calibration leaked allocs");

    // 7. vfs_bridge
    let dir_entries = vec![VfsDirEntry {
        name: String::from("item.txt"),
        is_dir: false,
        size: 100,
    }];
    let mounts = [ContainerMount {
        alias: String::from("docs"),
        host_path: String::from("/esp/EFI/docs"),
        mode: MountMode::ReadOnly,
    }];
    let mut pack_buf = Vec::with_capacity(256);
    let mut unpacked_entries = Vec::with_capacity(4);
    let mut unpacked_spare = Vec::with_capacity(4);
    let mut display_buf = String::with_capacity(128);
    let mut path_buf = String::with_capacity(256);
    pack_readdir_page_into(&dir_entries, 0, 1024, &mut pack_buf);
    unpack_readdir_page_into(&pack_buf, &mut unpacked_entries, &mut unpacked_spare).unwrap();
    let (_, a7, r7, b7) = measure_allocs(|| {
        for _ in 0..500 {
            mounts[0].validate().unwrap();
            pack_readdir_page_into(&dir_entries, 0, 1024, &mut pack_buf);
            let mut visited = 0usize;
            visit_readdir_page_refs(&pack_buf, |entry| {
                visited += entry.name.len();
            })
            .unwrap();
            black_box(visited);
            unpack_readdir_page_into(&pack_buf, &mut unpacked_entries, &mut unpacked_spare)
                .unwrap();
            sanitize_grant_display_name_into("/ntfs0/Movies/Film.mp4", false, &mut display_buf);
            resolve_scoped_access_into(
                "/mounts/docs/a.txt",
                false,
                false,
                &mounts,
                &[],
                None,
                &mut path_buf,
            )
            .unwrap();
        }
    });
    assert_eq!((a7, r7, b7), (0, 0, 0), "vfs_bridge leaked allocs");

    // 8. intent
    let catalog = parse_catalog(
        b"venus chrome+web+render=venus Chrome\n\
          music audacious Audacious\n",
    )
    .unwrap();
    let cat = IntentCatalog {
        bindings: &[],
        catalog: &catalog,
        programs: &[],
    };
    let mut intent_scratch = IntentScratch::new();
    let mut intent_out = IntentResolution {
        media: MediaType::Binary,
        verb: IntentVerb::View,
        default: IntentTarget::Native(NativeHandler::FilesPreview),
        is_user_override: false,
        candidates: Vec::with_capacity(8),
    };
    // Warm across alternating file types so Native & Container candidate pools hold capacity.
    for p in ["/a.txt", "/b.png", "/c.flac", "/d.pdf", "/e.archive.zip"] {
        resolve_intent_for_kind_into(
            p,
            false,
            None,
            None,
            cat,
            &mut intent_scratch,
            &mut intent_out,
        );
    }
    let mut open_buf = String::with_capacity(128);
    let mut preview_buf = String::with_capacity(2048);
    let png =
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x07\x80\x00\x00\x04\x38\x08\x06\x00\x00\x00";
    let (_, a8, r8, b8) = measure_allocs(|| {
        for i in 0..500usize {
            let p = match i & 3 {
                0 => "/a.txt",
                1 => "/b.png",
                2 => "/c.flac",
                _ => "/d.pdf",
            };
            resolve_intent_for_kind_into(
                p,
                false,
                None,
                None,
                cat,
                &mut intent_scratch,
                &mut intent_out,
            );
            sanitize_open_filename_into("/ntfs0/Report (2026).pdf", &mut open_buf).unwrap();
            describe_binary_preview_into(
                "/shot.png",
                MediaType::ImagePng,
                4096,
                png,
                &mut preview_buf,
            );
        }
    });
    assert_eq!((a8, r8, b8), (0, 0, 0), "intent leaked allocs");

    // 9. url_scheme_router
    let mut router = UrlSchemeRouter::default();
    let https = SchemeName::parse("https").unwrap();
    let grp = ContainerGroupLabel::parse("web").unwrap();
    for rid in 1..=8u32 {
        router
            .register_route(SchemeRouteRule {
                rule_id: rid,
                scheme: https,
                host_suffix: None,
                target: UrlRouteTarget::ContainerGroup(grp),
                is_external_network: true,
                force_owner_confirm: false,
            })
            .unwrap();
    }
    let mut url_out = String::with_capacity(1024);
    let mut url_bytes = Vec::with_capacity(1024);
    let mut url_rules = Vec::with_capacity(MAX_ROUTE_RULES);
    router.encode_policy_into(&mut url_bytes, &mut url_out);
    let url_doc = url_out.clone();
    let (_, a9, r9, b9) = measure_allocs(|| {
        for i in 0..500u64 {
            let _ = router
                .route_url(UrlCaller::HostOwner, "https://example.org/app", i * 10_000)
                .unwrap();
            router.encode_policy_into(&mut url_bytes, &mut url_out);
            router.encode_policy_bytes_into(&mut url_bytes);
            let _ = decode_policy_into(&url_doc, &mut url_rules).unwrap();
        }
    });
    assert_eq!((a9, r9, b9), (0, 0, 0), "url_scheme_router leaked allocs");

    // 10. trash_retention_policy
    let mut trash = TrashEngine::new();
    let vol1 = VolumeId(1);
    trash
        .register_volume(VolumePolicySpec::writable(vol1))
        .unwrap();
    let eid = trash
        .move_to_trash(
            TrashPrincipal::Container(1),
            vol1,
            "/a/b.txt",
            128,
            10_000,
            [0x22; 32],
        )
        .unwrap()
        .0;
    let mut plan = PrunePlan {
        expired_pruned: Vec::with_capacity(16),
        quota_pruned: Vec::with_capacity(16),
        explicit_purged: Vec::with_capacity(16),
        freed_bytes: 0,
    };
    let mut entries_list = Vec::with_capacity(16);
    let mut restore_buf = String::with_capacity(128);
    let (_, a10, r10, b10) = measure_allocs(|| {
        for _ in 0..500 {
            trash.apply_retention_and_quota_prune_into(10_500, &mut plan);
            trash.list_entry_ids_into(TrashPrincipal::Container(1), &mut entries_list);
            let mut visited = 0usize;
            trash.visit_entries(TrashPrincipal::Container(1), |e| {
                visited += e.original_path.len();
            });
            black_box(visited);
            let _ = trash
                .plan_restore_into(
                    TrashPrincipal::Container(1),
                    eid,
                    vol1,
                    true,
                    &mut restore_buf,
                )
                .unwrap();
            let _ = is_protected_system_path("/docs/hello.txt");
        }
    });
    assert_eq!(
        (a10, r10, b10),
        (0, 0, 0),
        "trash_retention_policy leaked allocs"
    );
}

#[test]
fn adversarial_650_plus_probes_across_all_ten_modules() {
    let mut probes = 0usize;

    // 1. Malformed 802.11 frames & truncated RSN / A-MSDU (80 probes)
    let mut scratch = Vec::new();
    for len in 0..40usize {
        let garbage = vec![0xFFu8; len];
        assert!(parse_beacon_or_probe(&garbage, 5180, -50, 1).is_none());
        assert!(decap_80211_data_to_eth(&garbage).is_none());
        assert!(decap_80211_data_to_eth_into(&garbage, &mut scratch).is_none());
        assert_eq!(visit_decap_80211_data_to_eth_refs(&garbage, |_| {}), 0);
        probes += 2;
    }

    // 2. Hostile UVC descriptors & malformed payload packets (80 probes)
    for len in 0..40usize {
        let bad_cfg = vec![len as u8; len];
        assert!(parse_uvc_config(&bad_cfg).is_err());
        let mut bad_pkt = vec![0x80u8; len];
        if len >= 2 {
            bad_pkt[0] = 200; // absurd header len
        }
        assert!(cranos_runtime::usb_uvc::parse_uvc_payload_packet(&bad_pkt).is_err());
        probes += 2;
    }

    // 3. Invalid serial baud/data/stop/parity combinations & FTDI truncation (80 probes)
    for baud in [0, 299, 3_000_001, u32::MAX] {
        let bad = LineCoding {
            baud_rate: baud,
            ..LineCoding::default_115200_8n1()
        };
        assert!(cdc_set_line_coding_frame(0, &bad).is_err());
        assert!(cp210x_set_baudrate_frame(0, baud).is_err());
        probes += 2;
    }
    for bad_bits in 0..36u8 {
        if !(5..=8).contains(&bad_bits) {
            let bad = LineCoding {
                data_bits: bad_bits,
                ..LineCoding::default_115200_8n1()
            };
            assert!(bad.validate().is_err());
        }
        assert!(cranos_runtime::usb_serial::ftdi_decode_rx_packet(&[]).is_err());
        probes += 2;
    }

    // 4. Hostile CranDesk tile fragments, out-of-bounds rects, LZ4 corruption (80 probes)
    let mut rx = TileReceiver::new();
    for i in 0..80usize {
        let mut pkt = vec![0u8; TILE_HEADER_LEN + 8];
        pkt[0] = KIND_TILE;
        pkt[2] = (i % 6) as u8;
        let fw = if i % 2 == 0 { 9999u16 } else { 1920u16 };
        pkt[8..10].copy_from_slice(&fw.to_le_bytes());
        pkt[10..12].copy_from_slice(&1080u16.to_le_bytes());
        pkt[16..18].copy_from_slice(&512u16.to_le_bytes());
        pkt[18..20].copy_from_slice(&512u16.to_le_bytes());
        pkt[20..24].copy_from_slice(&64u32.to_le_bytes());
        pkt[24..28].copy_from_slice(&((i * 70) as u32).to_le_bytes());
        assert!(rx.push_tile_datagram(&pkt).is_err());
        probes += 1;
    }

    // 5. NaN/Inf VR workspace poses + calibration collapsed floor attacks (100 probes)
    let mut ws = VrSpatialWorkspace::default();
    let mut cal = VrPlayspaceCalibration::default();
    for i in 0..50usize {
        let bad_val = if i % 2 == 0 { f32::NAN } else { f32::INFINITY };
        assert!(matches!(
            VrSpatialWorkspace::new(EyeHeightProfile::Custom(bad_val)),
            Err(WorkspaceError::InvalidEyeHeight(_))
        ));
        assert!(
            ws.set_eye_height(EyeHeightProfile::Custom(bad_val))
                .is_err()
        );
        let bad_pose = SpatialPose {
            position: SpatialVec3::new(bad_val, 1.2, -2.0),
            orientation: SpatialQuat::IDENTITY,
            scale: 1.0,
            curvature_rad: 0.0,
        };
        assert!(bad_pose.validated().is_err());
        let c_res = cal.apply_float_pose_reading_into(PlayspaceMode::Standing, bad_val, 0.0, None);
        assert!(c_res.guard_triggered);
        assert!(c_res.effective_eye_height_mm >= 1100);
        probes += 2;
    }

    // 6. VFS path traversal `/../`, NUL, backslash, restricted secrets (80 probes)
    let mounts = [ContainerMount {
        alias: String::from("m"),
        host_path: String::from("/vol0/app"),
        mode: MountMode::ReadOnly,
    }];
    let mut vfs_out = String::new();
    for attack in [
        "/../etc/passwd",
        "/mounts/m/../../etc/shadow",
        "/grants/1/../../root",
        "/vol0/bad\0path",
        "/mounts/m\\win",
        "/esp0/WIFI.KEY",
        "/esp0/EFI/cranos/WIFI.BAK",
        "/esp0/EFI/cranos/token",
        "/esp0/EFI/cranos/LOCK.KEY",
        "/esp0/EFI/cranos/STORE.KEY",
    ] {
        for full_ro in [false, true] {
            assert!(
                resolve_scoped_access_into(attack, full_ro, true, &mounts, &[], None, &mut vfs_out)
                    .is_err()
            );
            assert!(resolve_scoped_access(attack, full_ro, true, &mounts, &[], None).is_err());
            probes += 4;
        }
    }

    // 7. Intent malicious / traversal filenames & truncated binary headers (60 probes)
    let mut open_buf = String::new();
    let mut prev_buf = String::new();
    for i in 0..30usize {
        assert!(sanitize_open_filename_into("/..//...", &mut open_buf).is_err());
        let head = vec![0xFFu8; i];
        describe_binary_preview_into(
            "/corrupt.jpg",
            MediaType::ImageJpeg,
            u64::MAX,
            &head,
            &mut prev_buf,
        );
        assert!(prev_buf.contains("Size:"));
        probes += 2;
    }

    // 8. URL scheme router injection, Bidi, CRLF, tampered CRNURL01 (120 probes)
    let mut router = UrlSchemeRouter::default();
    for url in [
        "javascript:alert(1)",
        "vbscript:x",
        "data:text/html,hi",
        "blob:http://a",
        "about:blank",
        "shell:id",
        "file:///etc/passwd",
        "https://evil.com/\r\nHost: x",
        "https://evil.com/\u{202E}sh",
        "https://user@evil.com/",
        "https://evil.com:0/x",
        "https://evil.com/`id`",
    ] {
        for c in 1..=5u32 {
            assert!(router.route_url(UrlCaller::Container(c), url, 100).is_err());
            probes += 1;
        }
    }
    let mut rules_buf = Vec::new();
    let valid_doc = router.encode_policy();
    for idx in 0..60usize {
        let mut bad_doc = valid_doc.clone().into_bytes();
        let pos = idx % bad_doc.len();
        bad_doc[pos] ^= 0x01;
        if let Ok(s) = std::str::from_utf8(&bad_doc)
            && s != valid_doc
        {
            assert_eq!(
                decode_policy_into(s, &mut rules_buf),
                Err(UrlDenyReason::CorruptLedger)
            );
        }
        probes += 1;
    }

    // 9. Trash protected system paths, cross-principal, lock screen guards (80 probes)
    let mut trash = TrashEngine::new();
    trash
        .register_volume(VolumePolicySpec::writable(VolumeId(1)))
        .unwrap();
    for p in [
        "/",
        "/esp/EFI/cranos/cranos.efi",
        "/cranos/snapshots.img",
        "/cranos/LOCK.KEY",
        "/STORAGE.CPO",
        "/a/../b",
        "/a\0b",
        "/a/\u{202E}c",
    ] {
        for c in 1..=10u32 {
            assert_eq!(
                trash.authorize_trash_op(TrashPrincipal::Container(c), VolumeId(1), p, 100),
                if p.contains("..") || p.contains('\0') || p.contains('\u{202E}') {
                    Err(TrashError::InvalidPath)
                } else {
                    Err(TrashError::ProtectedSystemPath)
                }
            );
            probes += 1;
        }
    }

    assert!(
        probes >= 650,
        "expected >= 650 adversarial probes, ran {probes}"
    );
}

fn bench_case<R>(name: &str, iters: usize, mut f: impl FnMut(usize) -> R) {
    for i in 0..8 {
        black_box(f(i));
    }
    let t0 = Instant::now();
    let (_, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..iters {
            black_box(f(i));
            acc = acc.wrapping_add(1);
        }
        acc
    });
    let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
    println!(
        "BENCH {name}: iters={iters} ns_per_op={ns:.1} allocs={allocs} reallocs={reallocs} bytes={bytes}"
    );
}

#[test]
fn baseline_and_paired_abab_hotpath_bench() {
    // Same exact 10 existing-API baseline workloads as origin/main A1/A2 for apples-to-apples B1/B2!
    let bssid = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x01];
    let sta = [0x02, 0x00, 0x00, 0x00, 0x00, 0x42];
    let peer = [0x02, 0x00, 0x00, 0x00, 0x00, 0x99];
    let mut eth_pkt = Vec::with_capacity(1400);
    eth_pkt.extend_from_slice(&peer);
    eth_pkt.extend_from_slice(&sta);
    eth_pkt.extend_from_slice(&0x0800u16.to_be_bytes());
    eth_pkt.extend(std::iter::repeat_n(0x5Au8, 1386));
    let rx_dot11 = sample_qos_80211_frame(sta, bssid, peer, &eth_pkt[14..]);
    let beacons: Vec<Vec<u8>> = (0..16)
        .map(|i| sample_beacon([0x02, 0, 0, 0, 0, i as u8], &format!("CranAP-{i:02}")))
        .collect();
    bench_case("wifi_frame_data_and_scan_2000", 2_000, |i| {
        let enc = encap_eth_to_80211_qos_data(bssid, &eth_pkt, i as u16, 0, true).unwrap();
        let dec = decap_80211_data_to_eth(&rx_dot11).unwrap();
        let parsed =
            parse_beacon_or_probe(&beacons[i & 15], 5180, -40 - ((i & 7) as i8), i as u64).unwrap();
        let mut scan = ScanTable::new();
        scan.upsert(parsed);
        enc.len() + dec.len() + scan.entries().len()
    });

    let uvc_cfg = sample_uvc_cfg();
    let yuy2 = vec![0x33u8; 320 * 180 * 2];
    bench_case("usb_uvc_cfg_and_packetize_200", 200, |i| {
        let desc = parse_uvc_config(&uvc_cfg).unwrap();
        let pkts = packetize_uvc_frame(&yuy2, 1024, (i & 1) == 0, Some(i as u32), Some((10, 1)));
        desc.formats.len() + pkts.len()
    });

    let port = UsbSerialPortDesc {
        port_index: 0,
        chipset: SerialChipset::Ftdi(FtdiVariant::Ft232h),
        control_interface: 0,
        data_interface: 0,
        device_interface_count: 1,
        bulk_in: UsbSerialEndpoint {
            ep_addr: 0x81,
            max_packet_size: 512,
            interval: 0,
        },
        bulk_out: UsbSerialEndpoint {
            ep_addr: 0x02,
            max_packet_size: 512,
            interval: 0,
        },
        interrupt_in: None,
        acm_capabilities: 0,
        union_verified: false,
    };
    let coding = LineCoding::default_115200_8n1();
    let rx_payload = [0xABu8; 256];
    bench_case("usb_serial_config_and_rx_5000", 5_000, |i| {
        let ops = build_line_config_sequence(&port, &coding, (i & 1) == 0).unwrap();
        let baud = ftdi_decode_baud_rate(FtdiVariant::Ft232h, 0x001A, 0x0200, 0);
        let rx = ftdi_encode_rx_packet(0x01, 0x60, &rx_payload);
        ops.len() + baud as usize + rx.len()
    });

    let mut tile_bgra = Vec::with_capacity(64 * 64 * 4);
    for px in 0..(64 * 64) {
        tile_bgra.extend_from_slice(&[(px & 255) as u8, 60, 120, 0]);
    }
    let tile_lz4 = lz4_flex::block::compress(&tile_bgra);
    let split = tile_lz4.len() / 2;
    let mk_frag = |seq: u32, off: usize, slice: &[u8], flags: u8| {
        let mut p = vec![0u8; TILE_HEADER_LEN + slice.len()];
        p[0] = KIND_TILE;
        p[1] = flags;
        p[2] = TileEncoding::Lz4Bgra as u8;
        p[4..8].copy_from_slice(&seq.to_le_bytes());
        p[8..10].copy_from_slice(&1920u16.to_le_bytes());
        p[10..12].copy_from_slice(&1080u16.to_le_bytes());
        p[12..14].copy_from_slice(&128u16.to_le_bytes());
        p[14..16].copy_from_slice(&128u16.to_le_bytes());
        p[16..18].copy_from_slice(&64u16.to_le_bytes());
        p[18..20].copy_from_slice(&64u16.to_le_bytes());
        p[20..24].copy_from_slice(&(tile_lz4.len() as u32).to_le_bytes());
        p[24..28].copy_from_slice(&(off as u32).to_le_bytes());
        p[TILE_HEADER_LEN..].copy_from_slice(slice);
        p
    };
    let mut tile_rx = TileReceiver::new();
    let cand = [CandidateV4 {
        ip: [192, 168, 1, 50],
        port: 9970,
        kind: PathKind::Lan,
    }];
    let nonce = [0x42u8; 32];
    bench_case("crandesk_wire_tile_input_1000", 1_000, |i| {
        let seq = (i + 1) as u32;
        let p0 = mk_frag(seq, 0, &tile_lz4[..split], 0);
        let p1 = mk_frag(seq, split, &tile_lz4[split..], TILE_FLAG_FRAME_END);
        let _ = tile_rx.push_tile_datagram(&p0).unwrap();
        let done = tile_rx.push_tile_datagram(&p1).unwrap();
        let inp = encode_input_datagram(
            seq,
            i as u64,
            &InputAction::PointerMoveAbs { x: 0.5, y: 0.5 },
        );
        let ans = encode_discovery_answer(9, [192, 168, 1, 20], 9970, [1; 8], "CranOS");
        let parsed = decode_discovery_answer(&ans, 9).unwrap();
        let hello = encode_client_hello(
            "CranOS",
            CRANOS_CAPS,
            &cand,
            CodecMode::Tiles,
            120,
            20_000_000,
            &nonce,
        );
        inp.len() + parsed.port as usize + hello.len() + usize::from(done.unwrap_or(false))
    });

    let mut ws = VrSpatialWorkspace::new(EyeHeightProfile::Seated).unwrap();
    let h1 = ws
        .register_host(
            "cranos-local",
            "CranOS",
            HostTransport::LocalCranOs,
            [2560, 1440],
        )
        .unwrap();
    let mut panels = Vec::new();
    for w in 1..=8u32 {
        panels.push(
            ws.lift_window(
                h1,
                w,
                Some(String::from("work")),
                format!("Win {w}"),
                [1280, 800],
            )
            .unwrap(),
        );
    }
    let sample_pose = ws.panel(panels[0]).unwrap().pose;
    bench_case("vr_workspace_reposition_and_lift_2000", 2_000, |i| {
        let pid = panels[i % panels.len()];
        let mut p = sample_pose;
        p.position.x = ((i & 15) as f32) * 0.05;
        ws.reposition_panel(pid, p).unwrap();
        if i & 31 == 0 {
            let wid = 100 + ((i & 127) as u32);
            if let Ok(lid) = ws.lift_window(h1, wid, None, "TempWin", [1024, 768]) {
                let _ = ws.dock_panel(lid);
            }
        }
        ws.panels().len()
    });

    let mut cal = VrPlayspaceCalibration::default();
    bench_case("vr_calibration_mixed_5000", 5_000, |i| {
        let r = if i % 4 == 0 {
            cal.apply_head_floor_reading(PlayspaceMode::Standing, 250, 0)
        } else {
            cal.apply_head_floor_reading(PlayspaceMode::Standing, 1650 + ((i & 7) as i32), 0)
        };
        r.effective_eye_height_mm as usize
    });

    let entries: Vec<VfsDirEntry> = (0..40)
        .map(|i| VfsDirEntry {
            name: format!("file_{i:02}.txt"),
            is_dir: i % 5 == 0,
            size: (i as u64 + 1) * 1024,
        })
        .collect();
    let mounts = vec![ContainerMount {
        alias: String::from("work"),
        host_path: String::from("/vol0/work/projects"),
        mode: MountMode::ReadWrite,
    }];
    let grants = vec![DynamicGrant {
        id: 7,
        display_name: String::from("docs"),
        target: parse_host_path("/ntfs0/Docs").unwrap(),
        is_dir: true,
        writable: true,
    }];
    let home = parse_host_path("vol0:/cranos/homes/dev").unwrap();
    bench_case("vfs_bridge_dir_mount_grant_1000", 1_000, |i| {
        mounts[0].validate().unwrap();
        let (packed, _) = pack_readdir_page(&entries, 0, 2048);
        let decoded = unpack_readdir_page(&packed).unwrap();
        let san = sanitize_grant_display_name("/ntfs0/Videos/My Film (2026).mp4", false);
        let acc = resolve_scoped_access(
            if i & 1 == 0 {
                "/home/src/main.rs"
            } else {
                "/grants/7/docs/spec.pdf"
            },
            false,
            true,
            &mounts,
            &grants,
            Some(&home),
        )
        .unwrap();
        decoded.len() + san.len() + usize::from(acc.writable)
    });

    let catalog = parse_catalog(
        b"venus chrome+web+render=venus Chrome\n\
          music audacious Audacious\n\
          edit code Code\n\
          pdf zathura Zathura\n",
    )
    .unwrap();
    let bindings = [IntentBinding {
        media: MediaType::ImagePng,
        verb: IntentVerb::View,
        target: IntentTarget::Native(NativeHandler::FilesPreview),
    }];
    let png_head = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x07\x80\x00\x00\x04\x38\x08\x06\x00\x00\x00hello";
    bench_case("intent_resolve_preview_1000", 1_000, |i| {
        let path = match i & 3 {
            0 => "/data/notes.txt",
            1 => "/data/archive.tar.gz",
            2 => "/data/shot.png",
            _ => "/data/track.flac",
        };
        let res = resolve_intent_for_kind(path, false, None, None, &bindings, &catalog, &[]);
        let open = sanitize_open_filename("/ntfs0/My Notes (1).txt").unwrap();
        let preview =
            describe_binary_preview("/data/shot.png", MediaType::ImagePng, 4096, png_head);
        res.candidates.len() + open.len() + preview.len()
    });

    let mut router = UrlSchemeRouter::new(UrlRouterPolicy::default()).unwrap();
    let https = SchemeName::parse("https").unwrap();
    let work_lbl = ContainerGroupLabel::parse("work").unwrap();
    for rid in 1..=16u32 {
        let suffix = if rid == 1 {
            None
        } else {
            Some(HostSuffixPattern::parse(&format!(".s{rid}.corp.example")).unwrap())
        };
        router
            .register_route(SchemeRouteRule {
                rule_id: rid,
                scheme: https,
                host_suffix: suffix,
                target: UrlRouteTarget::ContainerGroup(work_lbl),
                is_external_network: true,
                force_owner_confirm: false,
            })
            .unwrap();
    }
    let encoded_policy = router.encode_policy();
    bench_case("url_router_codec_route_1000", 1_000, |i| {
        let r = router
            .route_url(
                UrlCaller::HostOwner,
                "https://app.s10.corp.example:8443/dashboard/view?tab=main",
                (i as u64) * 10_000,
            )
            .unwrap();
        let e = router.encode_policy();
        let d = decode_policy(&encoded_policy).unwrap();
        r.rule_id as usize + e.len() + d.rules.len()
    });

    let mut trash = TrashEngine::new();
    let vol1 = VolumeId(1);
    let vol2 = VolumeId(2);
    trash
        .register_volume(VolumePolicySpec {
            id: vol1,
            max_trash_bytes_override: Some(100_000),
            read_only: false,
        })
        .unwrap();
    trash
        .register_volume(VolumePolicySpec::writable(vol2))
        .unwrap();
    for k in 0..32u64 {
        let _ = trash
            .move_to_trash(
                TrashPrincipal::Container(1),
                vol1,
                &format!("/docs/item_{k:02}.txt"),
                1_000,
                1_000_000 + k,
                [0xAA; 32],
            )
            .unwrap();
    }
    bench_case("trash_retention_ops_2000", 2_000, |i| {
        let plan = trash.apply_retention_and_quota_prune(1_000_100 + (i as u64));
        let sh = is_protected_system_path("/home/alice/documents/notes.txt");
        let list = trash.list_entries(TrashPrincipal::Container(1));
        plan.expired_pruned.len() + list.len() + usize::from(sh)
    });

    // Paired ABAB owned vs zero-alloc _into/_ref comparisons across hot paths
    let mut wifi_buf = Vec::with_capacity(2048);
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(&format!("PAIR_{round}_wifi_owned_2000"), 2_000, |i| {
                let enc = encap_eth_to_80211_qos_data(bssid, &eth_pkt, i as u16, 0, true).unwrap();
                let dec = decap_80211_data_to_eth(&rx_dot11).unwrap();
                enc.len() + dec.len()
            }),
            _ => bench_case(&format!("PAIR_{round}_wifi_into_2000"), 2_000, |i| {
                encap_eth_to_80211_qos_data_into(bssid, &eth_pkt, i as u16, 0, true, &mut wifi_buf)
                    .unwrap();
                let l1 = wifi_buf.len();
                decap_80211_data_to_eth_into(&rx_dot11, &mut wifi_buf).unwrap();
                l1 + wifi_buf.len()
            }),
        }
    }

    let mut serial_frames = [UsbControlFrame::empty(); 4];
    let mut serial_rx = Vec::with_capacity(512);
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(&format!("PAIR_{round}_usb_serial_owned_5000"), 5_000, |i| {
                let ops = build_line_config_sequence(&port, &coding, (i & 1) == 0).unwrap();
                let rx = ftdi_encode_rx_packet(0x01, 0x60, &rx_payload);
                ops.len() + rx.len()
            }),
            _ => bench_case(&format!("PAIR_{round}_usb_serial_into_5000"), 5_000, |i| {
                let n = build_line_config_sequence_into(
                    &port,
                    &coding,
                    (i & 1) == 0,
                    &mut serial_frames,
                )
                .unwrap();
                ftdi_encode_rx_packet_into(0x01, 0x60, &rx_payload, &mut serial_rx);
                n + serial_rx.len()
            }),
        }
    }

    let mut url_bytes = Vec::with_capacity(1024);
    let mut url_out = String::with_capacity(1024);
    let mut url_rules = Vec::with_capacity(MAX_ROUTE_RULES);
    router.encode_policy_into(&mut url_bytes, &mut url_out);
    let doc = url_out.clone();
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(&format!("PAIR_{round}_url_codec_owned_1000"), 1_000, |_| {
                let e = router.encode_policy();
                let d = decode_policy(&doc).unwrap();
                e.len() + d.rules.len()
            }),
            _ => bench_case(&format!("PAIR_{round}_url_codec_into_1000"), 1_000, |_| {
                router.encode_policy_bytes_into(&mut url_bytes);
                let _ = decode_policy_into(&doc, &mut url_rules).unwrap();
                url_bytes.len() + url_rules.len()
            }),
        }
    }

    let mut vfs_pack_buf = Vec::with_capacity(2048);
    let mut vfs_san = String::with_capacity(128);
    let mut vfs_path = String::with_capacity(256);
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(&format!("PAIR_{round}_vfs_owned_1000"), 1_000, |_| {
                let (packed, _) = pack_readdir_page(&entries, 0, 2048);
                let decoded = unpack_readdir_page(&packed).unwrap();
                let san = sanitize_grant_display_name("/ntfs0/Videos/My Film (2026).mp4", false);
                let acc = resolve_scoped_access(
                    "/home/src/main.rs",
                    false,
                    true,
                    &mounts,
                    &grants,
                    Some(&home),
                )
                .unwrap();
                decoded.len() + san.len() + usize::from(acc.writable)
            }),
            _ => bench_case(&format!("PAIR_{round}_vfs_into_1000"), 1_000, |_| {
                pack_readdir_page_into(&entries, 0, 2048, &mut vfs_pack_buf);
                let mut count = 0usize;
                visit_readdir_page_refs(&vfs_pack_buf, |_| count += 1).unwrap();
                sanitize_grant_display_name_into(
                    "/ntfs0/Videos/My Film (2026).mp4",
                    false,
                    &mut vfs_san,
                );
                let acc = resolve_scoped_access_into(
                    "/home/src/main.rs",
                    false,
                    true,
                    &mounts,
                    &grants,
                    Some(&home),
                    &mut vfs_path,
                )
                .unwrap();
                count + vfs_san.len() + usize::from(acc.writable)
            }),
        }
    }

    let mut uvc_pkt_scratch = Vec::with_capacity(1024);
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(&format!("PAIR_{round}_uvc_pkt_owned_200"), 200, |i| {
                let pkts =
                    packetize_uvc_frame(&yuy2, 1024, (i & 1) == 0, Some(i as u32), Some((10, 1)));
                pkts.len()
            }),
            _ => bench_case(&format!("PAIR_{round}_uvc_pkt_visit_200"), 200, |i| {
                visit_uvc_packets_with_scratch(
                    &yuy2,
                    1024,
                    (i & 1) == 0,
                    Some(i as u32),
                    Some((10, 1)),
                    &mut uvc_pkt_scratch,
                    |p| {
                        black_box(p.len());
                    },
                )
            }),
        }
    }

    let mut crd_wire_buf = Vec::with_capacity(256);
    let mut crd_ans_out = DiscoveryAnswer {
        port: 0,
        fingerprint: [0; 8],
        caps: 0,
        name: String::with_capacity(64),
        candidates_v4: Vec::with_capacity(8),
    };
    encode_discovery_answer_into(
        9,
        [192, 168, 1, 20],
        9970,
        [1; 8],
        "CranOS",
        &mut crd_wire_buf,
    );
    let ans_wire = crd_wire_buf.clone();
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(&format!("PAIR_{round}_crandesk_owned_2000"), 2_000, |i| {
                let inp = encode_input_datagram(
                    i as u32,
                    i as u64,
                    &InputAction::PointerMoveAbs { x: 0.5, y: 0.5 },
                );
                let ans = encode_discovery_answer(9, [192, 168, 1, 20], 9970, [1; 8], "CranOS");
                let parsed = decode_discovery_answer(&ans_wire, 9).unwrap();
                let hello = encode_client_hello(
                    "CranOS",
                    CRANOS_CAPS,
                    &cand,
                    CodecMode::Tiles,
                    120,
                    20_000_000,
                    &nonce,
                );
                inp.len() + ans.len() + parsed.port as usize + hello.len()
            }),
            _ => bench_case(&format!("PAIR_{round}_crandesk_into_2000"), 2_000, |i| {
                encode_input_datagram_into(
                    i as u32,
                    i as u64,
                    &InputAction::PointerMoveAbs { x: 0.5, y: 0.5 },
                    &mut crd_wire_buf,
                );
                let l1 = crd_wire_buf.len();
                encode_discovery_answer_into(
                    9,
                    [192, 168, 1, 20],
                    9970,
                    [1; 8],
                    "CranOS",
                    &mut crd_wire_buf,
                );
                let l2 = crd_wire_buf.len();
                let _ = decode_discovery_answer_into(&ans_wire, 9, &mut crd_ans_out);
                encode_client_hello_into(
                    "CranOS",
                    CRANOS_CAPS,
                    &cand,
                    CodecMode::Tiles,
                    120,
                    20_000_000,
                    &nonce,
                    &mut crd_wire_buf,
                );
                l1 + l2 + crd_ans_out.port as usize + crd_wire_buf.len()
            }),
        }
    }

    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(&format!("PAIR_{round}_vr_cal_fault_5000"), 5_000, |i| {
                let r = cal.apply_head_floor_reading(
                    PlayspaceMode::Standing,
                    250 + ((i & 3) as i32),
                    0,
                );
                r.effective_eye_height_mm as usize
            }),
            _ => bench_case(&format!("PAIR_{round}_vr_cal_compact_5000"), 5_000, |i| {
                let r = cal.apply_head_floor_reading_into(
                    PlayspaceMode::Standing,
                    250 + ((i & 3) as i32),
                    0,
                    None,
                );
                r.effective_eye_height_mm as usize
            }),
        }
    }

    let intent_cat = IntentCatalog {
        bindings: &bindings,
        catalog: &catalog,
        programs: &[],
    };
    let mut intent_scratch = IntentScratch::new();
    let mut intent_out = IntentResolution {
        media: MediaType::Binary,
        verb: IntentVerb::View,
        default: IntentTarget::Native(NativeHandler::FilesPreview),
        is_user_override: false,
        candidates: Vec::with_capacity(8),
    };
    for p in [
        "/data/notes.txt",
        "/data/archive.tar.gz",
        "/data/shot.png",
        "/data/track.flac",
    ] {
        resolve_intent_for_kind_into(
            p,
            false,
            None,
            None,
            intent_cat,
            &mut intent_scratch,
            &mut intent_out,
        );
    }
    let mut intent_open_buf = String::with_capacity(128);
    let mut intent_prev_buf = String::with_capacity(2048);
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(&format!("PAIR_{round}_intent_owned_1000"), 1_000, |i| {
                let path = match i & 3 {
                    0 => "/data/notes.txt",
                    1 => "/data/archive.tar.gz",
                    2 => "/data/shot.png",
                    _ => "/data/track.flac",
                };
                let res =
                    resolve_intent_for_kind(path, false, None, None, &bindings, &catalog, &[]);
                let open = sanitize_open_filename("/ntfs0/My Notes (1).txt").unwrap();
                let preview =
                    describe_binary_preview("/data/shot.png", MediaType::ImagePng, 4096, png_head);
                res.candidates.len() + open.len() + preview.len()
            }),
            _ => bench_case(&format!("PAIR_{round}_intent_into_1000"), 1_000, |i| {
                let path = match i & 3 {
                    0 => "/data/notes.txt",
                    1 => "/data/archive.tar.gz",
                    2 => "/data/shot.png",
                    _ => "/data/track.flac",
                };
                resolve_intent_for_kind_into(
                    path,
                    false,
                    None,
                    None,
                    intent_cat,
                    &mut intent_scratch,
                    &mut intent_out,
                );
                sanitize_open_filename_into("/ntfs0/My Notes (1).txt", &mut intent_open_buf)
                    .unwrap();
                describe_binary_preview_into(
                    "/data/shot.png",
                    MediaType::ImagePng,
                    4096,
                    png_head,
                    &mut intent_prev_buf,
                );
                intent_out.candidates.len() + intent_open_buf.len() + intent_prev_buf.len()
            }),
        }
    }

    let mut trash_plan = PrunePlan {
        expired_pruned: Vec::with_capacity(32),
        quota_pruned: Vec::with_capacity(32),
        explicit_purged: Vec::with_capacity(32),
        freed_bytes: 0,
    };
    let mut trash_ids = Vec::with_capacity(32);
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(&format!("PAIR_{round}_trash_owned_2000"), 2_000, |i| {
                let plan = trash.apply_retention_and_quota_prune(1_000_100 + (i as u64));
                let list = trash.list_entries(TrashPrincipal::Container(1));
                plan.expired_pruned.len() + list.len()
            }),
            _ => bench_case(&format!("PAIR_{round}_trash_into_2000"), 2_000, |i| {
                trash.apply_retention_and_quota_prune_into(1_000_100 + (i as u64), &mut trash_plan);
                trash.list_entry_ids_into(TrashPrincipal::Container(1), &mut trash_ids);
                trash_plan.expired_pruned.len() + trash_ids.len()
            }),
        }
    }
}
