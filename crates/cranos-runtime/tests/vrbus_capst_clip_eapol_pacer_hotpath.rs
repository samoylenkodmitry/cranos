#![deny(unsafe_code)]

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::capture_storage::{
    CaptureSaveOutcome, CaptureSaveOutcomeRef, CaptureStore, CaptureTarget,
    ESP_CAPTURE_HEADROOM_BYTES, SavedCaptureNote, WritableVolumeInfo, choose_capture_target,
    choose_capture_target_into, classify_capture_file, is_safe_capture_filename,
    make_unique_short_name,
};
use cranos_runtime::clipboard::{
    ClipboardEntry, ClipboardHistory, ClipboardPolicy, ContainerClipboardGate, MimeOffering,
    MimeOfferingRef, decode_bundle, decode_bundle_into, decode_bundle_refs, encode_bundle,
    encode_bundle_into, encode_bundle_refs_into,
};
use cranos_runtime::driver_sdk::{GrantHandle, USB_MAX_BULK_LEN};
use cranos_runtime::frame_pacer::{
    DisplayError, DisplayId, DisplaySpec, FramePacer, MAX_PACED_DISPLAYS,
};
use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::text_edit::{EditKey, History, Reply, Rules, TextEdit};
use cranos_runtime::usb_serial::{
    FtdiVariant, MediatedSerialHost, SerialChipset, SerialReplayDevice, SerialReplayStep,
    USB_PID_CP2102, USB_PID_FTDI_FT232R, USB_VID_FTDI, USB_VID_SILABS,
    build_serial_config_descriptor, ftdi_encode_rx_packet, run_serial_selftest,
};
use cranos_runtime::vr_bus::{
    AudioFormat, BusError, Codec, GameAttach, GuestEvent, GuestEventRef, Message, VrBus, frame_len,
    is_valid_nvenc_eye_size, unfoveated_eye_width,
};
use cranos_runtime::wifi::controller::{WifiController, WifiHardware, WifiRxEvent};
use cranos_runtime::wifi::crypto::{aes_key_wrap, derive_ptk};
use cranos_runtime::wifi::eapol::{
    EAPOL_DESC_TYPE_RSN, EapolKeyFrame, EapolKeyFrameRef, FourWayHandshake, HandshakeError,
    HandshakeEvent, HandshakeOutput, KEY_INFO_ACK, KEY_INFO_ENC_KEY_DATA, KEY_INFO_INSTALL,
    KEY_INFO_MIC, KEY_INFO_PAIRWISE, KEY_INFO_SECURE, KEY_INFO_VERSION_HMAC_SHA1_AES,
};
use cranos_runtime::wifi::frame::{
    AssocLinkConfig, CIPHER_CCMP_128, FC_SUBTYPE_BEACON, FC_TYPE_MGMT, RsnInfo,
};
use cranos_runtime::wifi::profile::{WifiProfile, WifiProfileStore, validate_ssid};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { std::alloc::System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { std::alloc::System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOCS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING.with(|a| a.set(true));
    let res = f();
    COUNTING.with(|a| a.set(false));
    (res, ALLOCS.with(Cell::get), ALLOC_BYTES.with(Cell::get))
}

fn measure_paired_bench<F1, F2>(iters: usize, mut legacy: F1, mut optimized: F2) -> (f64, f64, f64)
where
    F1: FnMut() -> usize,
    F2: FnMut() -> usize,
{
    let mut warmup = 0usize;
    for _ in 0..2 {
        warmup ^= legacy();
        warmup ^= optimized();
    }
    black_box(warmup);

    let t_a1 = Instant::now();
    let mut s_a1 = 0usize;
    for _ in 0..iters {
        s_a1 ^= legacy();
    }
    let a1 = t_a1.elapsed().as_secs_f64();

    let t_b1 = Instant::now();
    let mut s_b1 = 0usize;
    for _ in 0..iters {
        s_b1 ^= optimized();
    }
    let b1 = t_b1.elapsed().as_secs_f64();

    let t_a2 = Instant::now();
    let mut s_a2 = 0usize;
    for _ in 0..iters {
        s_a2 ^= legacy();
    }
    let a2 = t_a2.elapsed().as_secs_f64();

    let t_b2 = Instant::now();
    let mut s_b2 = 0usize;
    for _ in 0..iters {
        s_b2 ^= optimized();
    }
    let b2 = t_b2.elapsed().as_secs_f64();

    black_box((s_a1, s_b1, s_a2, s_b2));
    let avg_a = ((a1 + a2) * 0.5) * 1e9 / iters as f64;
    let avg_b = ((b1 + b2) * 0.5) * 1e9 / iters as f64;
    (avg_a, avg_b, avg_a / avg_b.max(1.0))
}

// --- Shared Fixture Helpers ---

fn build_test_beacon(bssid: [u8; 6], ssid: &str, rsn: Option<&[u8]>) -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(&(FC_TYPE_MGMT | FC_SUBTYPE_BEACON).to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&[0xFF; 6]);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&0u64.to_le_bytes());
    f.extend_from_slice(&100u16.to_le_bytes());
    let cap: u16 = 0x0401 | if rsn.is_some() { 0x0010 } else { 0 };
    f.extend_from_slice(&cap.to_le_bytes());
    f.push(0);
    f.push(ssid.len() as u8);
    f.extend_from_slice(ssid.as_bytes());
    f.push(1);
    f.push(4);
    f.extend_from_slice(&[0x8C, 0x12, 0x98, 0x24]);
    f.push(3);
    f.push(1);
    f.push(6);
    if let Some(ie) = rsn {
        f.extend_from_slice(ie);
    }
    f
}

fn build_gtk_kde(key_id: u8, gtk: &[u8; 16]) -> Vec<u8> {
    let mut kde = Vec::with_capacity(24);
    kde.push(0xDD);
    kde.push(22);
    kde.extend_from_slice(&[0x00, 0x0F, 0xAC, 0x01]);
    kde.push(key_id & 0x03);
    kde.push(0x00);
    kde.extend_from_slice(gtk);
    kde
}

fn pad_key_data(mut data: Vec<u8>) -> Vec<u8> {
    if !data.len().is_multiple_of(8) || data.len() < 16 {
        data.push(0xDD);
        while !data.len().is_multiple_of(8) || data.len() < 16 {
            data.push(0x00);
        }
    }
    data
}

struct MockWifiHw {
    mac: [u8; 6],
    active_bss: bool,
    ptk_installed: bool,
    gtk_installed: bool,
    fail_on_send_mgmt: bool,
    rx_events: Vec<WifiRxEvent>,
    tx_eth_frames: Vec<(Vec<u8>, bool)>,
    clear_keys_calls: usize,
}

impl MockWifiHw {
    fn new(mac: [u8; 6]) -> Self {
        Self {
            mac,
            active_bss: false,
            ptk_installed: false,
            gtk_installed: false,
            fail_on_send_mgmt: false,
            rx_events: Vec::with_capacity(16),
            tx_eth_frames: Vec::with_capacity(16),
            clear_keys_calls: 0,
        }
    }
}

impl WifiHardware for MockWifiHw {
    fn mac(&self) -> [u8; 6] {
        self.mac
    }
    fn start_scan(&mut self, _channels: &[u8]) -> Result<(), String> {
        Ok(())
    }
    fn tune_and_prepare_bss(
        &mut self,
        _bssid: [u8; 6],
        _channel: u8,
        _freq_mhz: u16,
        _beacon_interval: u16,
    ) -> Result<(), String> {
        self.active_bss = true;
        Ok(())
    }
    fn configure_associated(
        &mut self,
        _bssid: [u8; 6],
        _aid: u16,
        _beacon_interval: u16,
        _link: AssocLinkConfig,
    ) -> Result<(), String> {
        Ok(())
    }
    fn send_mgmt(&mut self, _frame: &[u8]) -> Result<(), String> {
        if self.fail_on_send_mgmt {
            return Err(String::from("simulated mgmt failure"));
        }
        Ok(())
    }
    fn send_eapol(
        &mut self,
        _dst_mac: [u8; 6],
        _payload: &[u8],
        _protected: bool,
    ) -> Result<(), String> {
        Ok(())
    }
    fn send_eth_frame(&mut self, eth_frame: &[u8], protected: bool) -> bool {
        self.tx_eth_frames.push((eth_frame.to_vec(), protected));
        true
    }
    fn install_pairwise_key(&mut self, _tk: [u8; 16]) -> Result<(), String> {
        self.ptk_installed = true;
        Ok(())
    }
    fn install_group_key(
        &mut self,
        _key_id: u8,
        _gtk: [u8; 16],
        _rsc: [u8; 6],
    ) -> Result<(), String> {
        self.gtk_installed = true;
        Ok(())
    }
    fn clear_keys(&mut self) {
        self.clear_keys_calls += 1;
        self.ptk_installed = false;
        self.gtk_installed = false;
    }
    fn teardown_bss(&mut self) {
        self.active_bss = false;
        self.clear_keys();
    }
    fn has_active_bss(&self) -> bool {
        self.active_bss
    }
    fn is_ptk_installed(&self) -> bool {
        self.ptk_installed
    }
    fn is_gtk_installed(&self) -> bool {
        self.gtk_installed
    }
    fn poll_events(&mut self, out: &mut Vec<WifiRxEvent>) {
        out.append(&mut self.rx_events);
    }
}

struct EapolHandshakeFixtures {
    pmk: [u8; 32],
    aa: [u8; 6],
    spa: [u8; 6],
    snonce: [u8; 32],
    sta_rsn: Vec<u8>,
    m1: Vec<u8>,
    m3: Vec<u8>,
    group_m1: Vec<u8>,
}

fn build_eapol_handshake_frames() -> EapolHandshakeFixtures {
    let profile =
        WifiProfile::from_passphrase("CranOS-Lab", "SYNTHETIC-TEST-KEY-229", false).unwrap();
    let pmk = *profile.credentials.psk().unwrap();
    let aa = [0xAA, 0xBB, 0xCC, 0x11, 0x22, 0x33];
    let spa = [0x02, 0x10, 0x20, 0x30, 0x40, 0x50];
    let anonce = [0x11u8; 32];
    let snonce = [0x22u8; 32];
    let sta_rsn = RsnInfo::build_sta_wpa2_ie(CIPHER_CCMP_128);
    let ptk = derive_ptk(&pmk, aa, spa, &anonce, &snonce);

    let m1 = EapolKeyFrame {
        version: 2,
        desc_type: EAPOL_DESC_TYPE_RSN,
        key_info: KEY_INFO_VERSION_HMAC_SHA1_AES | KEY_INFO_PAIRWISE | KEY_INFO_ACK,
        key_len: 16,
        replay_counter: 1,
        nonce: anonce,
        key_iv: [0; 16],
        key_rsc: [0; 8],
        key_mic: [0; 16],
        key_data: Vec::new(),
    }
    .serialize(None);

    let gtk1 = [0x5Au8; 16];
    let mut m3_plain_buf = sta_rsn.clone();
    m3_plain_buf.extend_from_slice(&build_gtk_kde(1, &gtk1));
    let m3_kd = aes_key_wrap(&ptk.kek, &pad_key_data(m3_plain_buf)).unwrap();
    let m3 = EapolKeyFrame {
        version: 2,
        desc_type: EAPOL_DESC_TYPE_RSN,
        key_info: KEY_INFO_VERSION_HMAC_SHA1_AES
            | KEY_INFO_PAIRWISE
            | KEY_INFO_INSTALL
            | KEY_INFO_ACK
            | KEY_INFO_MIC
            | KEY_INFO_SECURE
            | KEY_INFO_ENC_KEY_DATA,
        key_len: 16,
        replay_counter: 2,
        nonce: anonce,
        key_iv: [0; 16],
        key_rsc: [7, 0, 0, 0, 0, 0, 0, 0],
        key_mic: [0; 16],
        key_data: m3_kd,
    }
    .serialize(Some(&ptk.kck));

    let gtk2 = [0x9Cu8; 16];
    let g1_kd = aes_key_wrap(&ptk.kek, &pad_key_data(build_gtk_kde(2, &gtk2))).unwrap();
    let group_m1 = EapolKeyFrame {
        version: 2,
        desc_type: EAPOL_DESC_TYPE_RSN,
        key_info: KEY_INFO_VERSION_HMAC_SHA1_AES
            | KEY_INFO_ACK
            | KEY_INFO_MIC
            | KEY_INFO_SECURE
            | KEY_INFO_ENC_KEY_DATA,
        key_len: 16,
        replay_counter: 3,
        nonce: [0; 32],
        key_iv: [0; 16],
        key_rsc: [9, 0, 0, 0, 0, 0, 0, 0],
        key_mic: [0; 16],
        key_data: g1_kd,
    }
    .serialize(Some(&ptk.kck));

    EapolHandshakeFixtures {
        pmk,
        aa,
        spa,
        snonce,
        sta_rsn,
        m1,
        m3,
        group_m1,
    }
}

fn push_packed_vr_msg(dst: &mut Vec<u8>, msg: Message<'_>) {
    let mut tmp = vec![0u8; msg.encoded_len().unwrap()];
    let n = msg.encode_into_slice(&mut tmp).unwrap();
    dst.extend_from_slice(&tmp[..n]);
}

#[test]
fn bit_exact_parity_across_all_nine_modules() {
    // 1. vr_bus parity (push_guest_rx vs push_guest_rx_with + fragmented rx)
    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 5,
    };
    let mut bus_a = VrBus::new();
    let mut bus_b = VrBus::new();
    bus_b.reserve_clients(2);
    bus_a.register_client(grant).unwrap();
    bus_b.register_client(grant).unwrap();

    let game = GameAttach {
        name: String::from("CranVR Beat"),
        eye_w: 1680,
        eye_h: 1920,
        fps: 120,
        codec: Codec::Hevc,
    };
    let mut wire_pre = Vec::new();
    push_packed_vr_msg(&mut wire_pre, Message::Hello);
    push_packed_vr_msg(&mut wire_pre, Message::GameAttach(&game));
    push_packed_vr_msg(&mut wire_pre, Message::DecoderConfig(&[1, 2, 3, 4]));
    push_packed_vr_msg(
        &mut wire_pre,
        Message::GameAudio {
            format: AudioFormat::Pcm16,
            sequence: 42,
            data: &[0x11; 64],
        },
    );
    push_packed_vr_msg(
        &mut wire_pre,
        Message::Haptic {
            hand: 1,
            duration_s: 0.25,
            freq: 160.0,
            amplitude: 0.75,
        },
    );
    push_packed_vr_msg(&mut wire_pre, Message::GameScreen(&[0x5A; 128]));
    push_packed_vr_msg(&mut wire_pre, Message::MicWanted(true));
    push_packed_vr_msg(&mut wire_pre, Message::TrackingWish(90));
    let mut wire_detach = Vec::new();
    push_packed_vr_msg(&mut wire_detach, Message::GameDetach);

    for chunk in wire_pre.chunks(19) {
        bus_a.push_guest_rx(grant, chunk).unwrap();
    }
    let mut ev_a = Vec::new();
    while let Some(ev) = bus_a.pop_event(grant) {
        ev_a.push(ev);
    }
    bus_a.push_guest_rx(grant, &wire_detach).unwrap();
    while let Some(ev) = bus_a.pop_event(grant) {
        ev_a.push(ev);
    }
    let mut ev_b = Vec::new();
    for chunk in wire_pre.chunks(19) {
        bus_b
            .push_guest_rx_with(grant, chunk, |r| ev_b.push(r.to_owned()))
            .unwrap();
    }
    bus_b
        .push_guest_rx_with(grant, &wire_detach, |r| ev_b.push(r.to_owned()))
        .unwrap();
    assert_eq!(ev_a, ev_b);
    assert_eq!(bus_a.is_attached(grant), bus_b.is_attached(grant));
    let mut tx_a = [0u8; 64];
    let mut tx_b = [0u8; 64];
    let na = bus_a.drain_guest_tx_into(grant, &mut tx_a);
    let nb = bus_b.drain_guest_tx_into(grant, &mut tx_b);
    assert_eq!(&tx_a[..na], &tx_b[..nb]);
    assert!(is_valid_nvenc_eye_size([
        unfoveated_eye_width([2064, 2208]),
        1800
    ]));

    // 2. capture_storage parity
    let vols = [
        WritableVolumeInfo {
            mount: String::from("/usb0"),
            label: String::from("BACKUP"),
            disk_idx: 0,
            part_num: 1,
            free_bytes: 900 << 20,
            total_bytes: 1024 << 20,
            is_esp: false,
        },
        WritableVolumeInfo {
            mount: String::from("/data0"),
            label: String::from("CRANOS_DATA"),
            disk_idx: 1,
            part_num: 1,
            free_bytes: 128 << 20,
            total_bytes: 256 << 20,
            is_esp: false,
        },
    ];
    let t_ref =
        choose_capture_target(&vols, Some(512 << 20), "video", "clip.mp4", 4 << 20).unwrap();
    let mut t_into = CaptureTarget::default();
    choose_capture_target_into(
        &vols,
        Some(512 << 20),
        "video",
        "clip.mp4",
        4 << 20,
        &mut t_into,
    )
    .unwrap();
    assert_eq!(t_ref, t_into);

    let mut store_a = CaptureStore::new();
    let mut store_b = CaptureStore::new();
    let p_a = store_a
        .stage_capture(
            String::from("shot-001.png"),
            "image/png",
            "screenshot",
            vec![1, 2, 3, 4],
            100,
        )
        .unwrap();
    let p_b = store_b
        .stage_capture(
            String::from("shot-001.png"),
            "image/png",
            "screenshot",
            vec![1, 2, 3, 4],
            100,
        )
        .unwrap();
    let r_a = store_a.rename_on_collision("shot-001.png").unwrap();
    let mut r_b = String::new();
    store_b
        .rename_on_collision_into("shot-001.png", &mut r_b)
        .unwrap();
    assert_eq!(r_a, r_b);
    let note_a = store_a.complete_save(
        &r_a,
        p_a.token,
        CaptureSaveOutcome::Durable(String::from("/data0/Pictures/Screenshots/shot-002.png")),
    );
    let mut note_b = SavedCaptureNote::default();
    store_b.complete_save_ref_into(
        &r_b,
        p_b.token,
        CaptureSaveOutcomeRef::Durable("/data0/Pictures/Screenshots/shot-002.png"),
        &mut note_b,
    );
    assert_eq!(note_a, note_b);
    assert_eq!(note_a.user_note("Saved"), {
        let mut s = String::new();
        note_b.write_user_note("Saved", &mut s);
        s
    });
    assert_eq!(
        make_unique_short_name("shot.png", &[make_unique_short_name("shot.png", &[])]),
        *b"SHOT~1  PNG"
    );

    // 3. clipboard parity (wire codec, write_preview, history ring > MAX_HISTORY_ENTRIES)
    let offs_owned = vec![
        MimeOffering {
            mime: String::from("text/plain;charset=utf-8"),
            data: b"  hello\tCranOS\nworld  ".to_vec(),
        },
        MimeOffering {
            mime: String::from("image/png"),
            data: vec![0x89; 2048],
        },
    ];
    let offs_ref = [
        MimeOfferingRef {
            mime: "text/plain;charset=utf-8",
            data: b"  hello\tCranOS\nworld  ",
        },
        MimeOfferingRef {
            mime: "image/png",
            data: &offs_owned[1].data,
        },
    ];
    let w_a = encode_bundle(&offs_owned).unwrap();
    let mut w_b = Vec::new();
    encode_bundle_refs_into(&offs_ref, &mut w_b).unwrap();
    assert_eq!(w_a, w_b);
    let d_owned = decode_bundle(&w_a).unwrap();
    let d_stack = decode_bundle_refs(&w_b).unwrap();
    let mut d_vec = Vec::new();
    decode_bundle_into(&w_b, &mut d_vec).unwrap();
    assert_eq!(d_stack.as_slice(), d_vec.as_slice());
    assert_eq!(d_owned.len(), d_stack.len());

    let entry_sample = ClipboardEntry {
        generation: 1,
        source: String::from("host"),
        source_binding: None,
        timestamp_ns: 1,
        offerings: vec![MimeOffering {
            mime: String::from("application/octet-stream"),
            data: vec![7; 3072],
        }],
    };
    let mut prev_into = String::new();
    entry_sample.write_preview(12, &mut prev_into);
    assert_eq!(prev_into, entry_sample.preview(12));
    assert_eq!(prev_into, "[application/octet-stream \u{00B7} 3 KiB]");

    let mut hist_a = ClipboardHistory::new();
    let mut hist_b = ClipboardHistory::new();
    for i in 0..24u64 {
        let payload = format!("item-{i:02}");
        hist_a
            .push_offerings(
                String::from("app"),
                None,
                i,
                vec![MimeOffering {
                    mime: String::from("text/plain;charset=utf-8"),
                    data: payload.as_bytes().to_vec(),
                }],
            )
            .unwrap();
        let (gen_b, changed) = hist_b
            .push_offering_refs_if_changed(
                "app",
                None,
                i,
                &[MimeOfferingRef {
                    mime: "text/plain;charset=utf-8",
                    data: payload.as_bytes(),
                }],
            )
            .unwrap();
        assert!(changed);
        assert_eq!(gen_b, hist_a.current_generation());
    }
    assert_eq!(hist_a.entries(), hist_b.entries());

    // 4. wifi::eapol parity
    let EapolHandshakeFixtures {
        pmk,
        aa,
        spa,
        snonce,
        sta_rsn,
        m1,
        m3,
        group_m1,
    } = build_eapol_handshake_frames();
    let mut hs_a = FourWayHandshake::new(pmk, aa, spa, snonce, sta_rsn.clone(), sta_rsn.clone());
    let mut hs_b = FourWayHandshake::new(pmk, aa, spa, snonce, sta_rsn.clone(), sta_rsn.clone());
    let mut out_buf = Vec::new();
    assert_eq!(
        hs_a.on_eapol_frame(&m1).unwrap(),
        HandshakeOutput::SendM2({
            assert_eq!(
                hs_b.on_eapol_frame_into(&m1, &mut out_buf).unwrap(),
                HandshakeEvent::SendM2
            );
            out_buf.clone()
        })
    );
    let m4_a = hs_a.on_eapol_frame(&m3).unwrap();
    let ev_b = hs_b.on_eapol_frame_into(&m3, &mut out_buf).unwrap();
    match (m4_a, ev_b) {
        (
            HandshakeOutput::Complete {
                m4_frame,
                ptk_tk,
                gtk,
            },
            HandshakeEvent::Complete {
                ptk_tk: tk_b,
                gtk: gtk_b,
            },
        ) => {
            assert_eq!(m4_frame, out_buf);
            assert_eq!(ptk_tk, tk_b);
            assert_eq!(gtk, gtk_b);
        }
        other => panic!("unexpected M3 output: {other:?}"),
    }
    let g_a = hs_a.on_eapol_frame(&group_m1).unwrap();
    let g_b = hs_b.on_eapol_frame_into(&group_m1, &mut out_buf).unwrap();
    assert!(matches!(
        (g_a, g_b),
        (
            HandshakeOutput::GroupKeyRotated { .. },
            HandshakeEvent::GroupKeyRotated { .. }
        )
    ));
    let parsed_owned = EapolKeyFrame::parse(&m3).unwrap();
    let parsed_ref = EapolKeyFrameRef::parse(&m3).unwrap();
    assert_eq!(parsed_owned.key_data.as_slice(), parsed_ref.key_data);

    // 5. wifi::controller parity (scan -> open assoc -> ETH TX/RX + pop_rx_eth_into)
    let mut ctrl = WifiController::new(MockWifiHw::new(spa));
    ctrl.reserve_poll_scratch(8);
    let open_p = WifiProfile::open("OpenNet", false).unwrap();
    ctrl.connect(open_p, [0; 32], 10);
    ctrl.hw_mut().rx_events.push(WifiRxEvent::BeaconOrProbe {
        frame: build_test_beacon(aa, "OpenNet", None),
        freq_mhz: 2437,
        rssi_dbm: -45,
    });
    ctrl.hw_mut().rx_events.push(WifiRxEvent::ScanComplete);
    let _ = ctrl.poll_once(20, || Ok([0; 32]));
    ctrl.hw_mut().rx_events.push(WifiRxEvent::EthData {
        frame: vec![0xDE, 0xAD, 0xBE, 0xEF],
        was_protected: false,
    });
    let _ = ctrl.poll_once(30, || Ok([0; 32]));
    let mut eth_out = Vec::new();
    if ctrl.is_data_port_open() {
        assert!(ctrl.pop_rx_eth_into(&mut eth_out));
        assert_eq!(eth_out, [0xDE, 0xAD, 0xBE, 0xEF]);
    }

    // 6. wifi::profile parity
    let mut wstore = WifiProfileStore::new();
    let mut p_alpha = WifiProfile::open("Alpha\"Lab\\1", true).unwrap();
    p_alpha.priority = 20;
    let mut p_beta = WifiProfile::from_psk("BetaNet", [0x33; 32], true).unwrap();
    p_beta.priority = 5;
    wstore.upsert(p_alpha.clone()).unwrap();
    wstore.upsert(p_beta.clone()).unwrap();
    assert_eq!(
        wstore
            .best_match_for_ssids(["BetaNet", "Alpha\"Lab\\1", "BetaNet"])
            .unwrap()
            .ssid,
        "BetaNet"
    );
    let mut sum_into = String::new();
    p_beta.write_redacted_summary(&mut sum_into);
    assert_eq!(sum_into, p_beta.redacted_summary());
    let mut json_into = String::new();
    wstore.write_redacted_json(&mut json_into);
    assert_eq!(json_into, wstore.redacted_json());
    let mut enc_into = Vec::new();
    wstore.encode_into(&mut enc_into).unwrap();
    assert_eq!(enc_into, wstore.encode().unwrap());

    // 7. frame_pacer parity + O(1) S3 resume gap jump
    let mut pacer_a = FramePacer::default();
    let mut pacer_b = FramePacer::default();
    for p in [&mut pacer_a, &mut pacer_b] {
        p.add_or_update_display(DisplaySpec {
            id: DisplayId(1),
            connector: String::from("eDP-1"),
            refresh_mhz: 144_000,
            vrr_range_mhz: None,
            vblank_phase_us: 0,
        })
        .unwrap();
        p.add_or_update_display(DisplaySpec {
            id: DisplayId(2),
            connector: String::from("HDMI-A-1"),
            refresh_mhz: 60_000,
            vrr_range_mhz: None,
            vblank_phase_us: 1_500,
        })
        .unwrap();
    }
    let mut g_into = Vec::new();
    let mut g_with_seqs = Vec::new();
    for t in [7_000u64, 17_000, 3_600_000_000] {
        let legacy = pacer_a.poll_due_presents(t, false);
        pacer_b.poll_due_presents_into(t, false, &mut g_into);
        assert_eq!(legacy, g_into);
    }
    pacer_b.poll_due_presents_with(3_600_050_000, false, |g| g_with_seqs.push(g.vblank_seq));
    assert_eq!(g_with_seqs.len(), 2);

    // 8. usb_serial parity (inline FTDI framing matches ftdi_encode_rx_packet)
    let ftdi_cfg =
        build_serial_config_descriptor(SerialChipset::Ftdi(FtdiVariant::Ft232r), 1, 64, 64);
    let (mut sdev, _sh_c, sh_d, _) =
        SerialReplayDevice::new(USB_VID_FTDI, USB_PID_FTDI_FT232R, 77, ftdi_cfg, 0).unwrap();
    sdev.loopback_enabled = true;
    assert_eq!(sdev.usb_bulk_out(sh_d, 0x02, b"ATZ\r").unwrap(), 4);
    let mut rx_wire = [0u8; 64];
    let rx_len = sdev.usb_bulk_in(sh_d, 0x81, &mut rx_wire).unwrap();
    let oracle_wire =
        ftdi_encode_rx_packet(sdev.ftdi_modem_status, sdev.ftdi_line_status, b"ATZ\r");
    assert_eq!(&rx_wire[..rx_len], oracle_wire.as_slice());
    assert!(run_serial_selftest(24, 2).unwrap().passed);

    // 9. text_edit parity (hidden_into, paste_with_scratch, History join/undo/redo)
    let mut txt_a = String::from("hello\r\n");
    let mut txt_b = String::from("hello\r\n");
    let mut ed_a = TextEdit::at(&txt_a, 3);
    let mut ed_b = TextEdit::at(&txt_b, 3);
    let mut hid_buf = String::new();
    let hid_ed_b = ed_b.hidden_into(&txt_b, &mut hid_buf);
    let (hid_str_a, hid_ed_a) = ed_a.hidden(&txt_a);
    assert_eq!((hid_buf, hid_ed_b), (hid_str_a, hid_ed_a));

    let page_rules = Rules {
        lines: 4,
        max: 256,
        secret: false,
    };
    let single_rules = Rules {
        lines: 1,
        max: 256,
        secret: false,
    };
    let mut scratch = String::new();
    assert_eq!(
        ed_a.paste(&mut txt_a, "x\r\ny\t\x07z", page_rules),
        ed_b.paste_with_scratch(&mut txt_b, "x\r\ny\t\x07z", page_rules, &mut scratch)
    );
    assert_eq!((txt_a, ed_a), (txt_b, ed_b));

    let mut uni_a = String::from("aé");
    let mut uni_b = String::from("aé");
    let mut ue_a = TextEdit::at(&uni_a, 1);
    let mut ue_b = TextEdit::at(&uni_b, 1);
    assert_eq!(
        ue_a.paste(&mut uni_a, "b\r\né\u{0085}c\t\x7f!\n", single_rules),
        ue_b.paste_with_scratch(
            &mut uni_b,
            "b\r\né\u{0085}c\t\x7f!\n",
            single_rules,
            &mut scratch
        )
    );
    assert_eq!((&uni_a, ue_a), (&uni_b, ue_b));
    let mut uni_hid = String::new();
    let uni_h_b = ue_b.hidden_into(&uni_b, &mut uni_hid);
    let (uni_h_a_str, uni_h_a) = ue_a.hidden(&uni_a);
    assert_eq!((uni_hid, uni_h_b), (uni_h_a_str, uni_h_a));

    let mut hist = History::default();
    let mut h_txt = String::new();
    let mut h_ed = TextEdit::default();
    for ch in "hello world".chars() {
        let _ = hist.key(
            &mut h_ed,
            &mut h_txt,
            EditKey::Char(ch),
            false,
            false,
            page_rules,
        );
    }
    assert_eq!(h_txt, "hello world");
    assert_eq!(
        hist.key(
            &mut h_ed,
            &mut h_txt,
            EditKey::Char('z'),
            false,
            true,
            page_rules
        ),
        Reply::Changed
    );
    assert_eq!(h_txt, "hello ");
    assert_eq!(
        hist.key(
            &mut h_ed,
            &mut h_txt,
            EditKey::Char('z'),
            false,
            true,
            page_rules
        ),
        Reply::Changed
    );
    assert_eq!(h_txt, "");
    assert_eq!(
        hist.key(
            &mut h_ed,
            &mut h_txt,
            EditKey::Char('y'),
            false,
            true,
            page_rules
        ),
        Reply::Changed
    );
    assert_eq!(
        hist.key(
            &mut h_ed,
            &mut h_txt,
            EditKey::Char('y'),
            false,
            true,
            page_rules
        ),
        Reply::Changed
    );
    assert_eq!(h_txt, "hello world");
}

#[test]
fn zero_allocation_steady_state_canary_all_nine_modules() {
    // 1. vr_bus warmup
    let vgrant = ClientGrant {
        service_generation: 1,
        client_generation: 4,
    };
    let mut bus = VrBus::new();
    bus.reserve_clients(2);
    bus.register_client(vgrant).unwrap();
    let game = GameAttach {
        name: String::from("VR"),
        eye_w: 1680,
        eye_h: 1920,
        fps: 120,
        codec: Codec::Hevc,
    };
    let mut vbuf = [0u8; 256];
    let n_hello = Message::Hello.encode_into_slice(&mut vbuf).unwrap();
    bus.push_guest_rx_with(vgrant, &vbuf[..n_hello], |_| {})
        .unwrap();
    let n_att = Message::GameAttach(&game)
        .encode_into_slice(&mut vbuf)
        .unwrap();
    bus.push_guest_rx_with(vgrant, &vbuf[..n_att], |_| {})
        .unwrap();
    let mut vtx = [0u8; 256];
    let _ = bus.drain_guest_tx_into(vgrant, &mut vtx);
    let audio_bytes = [0xAAu8; 64];
    let n_audio = Message::GameAudio {
        format: AudioFormat::Pcm16,
        sequence: 1,
        data: &audio_bytes,
    }
    .encode_into_slice(&mut vbuf)
    .unwrap();
    let tracking_payload = [0x55u8; 64];
    let mut vtx_drained = [0u8; 256];
    // Warm up spare_pool in VrBus::send.
    for _ in 0..2 {
        bus.send(vgrant, Message::Tracking(&tracking_payload))
            .unwrap();
        let _ = bus.drain_guest_tx_into(vgrant, &mut vtx_drained);
    }

    // 2. capture_storage warmup
    let vols = [WritableVolumeInfo {
        mount: String::from("/data0"),
        label: String::from("CRANOS_DATA"),
        disk_idx: 1,
        part_num: 1,
        free_bytes: 256 << 20,
        total_bytes: 512 << 20,
        is_esp: false,
    }];
    let mut cap_target = CaptureTarget::default();
    choose_capture_target_into(
        &vols,
        Some(512 << 20),
        "screenshot",
        "shot.png",
        4096,
        &mut cap_target,
    )
    .unwrap();
    let mut cap_store = CaptureStore::new();
    let pend = cap_store
        .stage_capture(
            String::from("shot-001.png"),
            "image/png",
            "screenshot",
            vec![1; 64],
            10,
        )
        .unwrap();
    let mut cap_note = SavedCaptureNote::default();
    cap_store.complete_save_ref_into(
        "shot-001.png",
        pend.token,
        CaptureSaveOutcomeRef::Durable("/data0/Pictures/Screenshots/shot-001.png"),
        &mut cap_note,
    );
    let mut cap_user = String::with_capacity(128);
    let mut cap_name = String::with_capacity(64);
    let mut cap_short = [[b' '; 11]; 1];
    cap_short[0] = make_unique_short_name("shot-001.png", &[]);

    // 3. clipboard warmup (fill all 16 history slots with >= 64B buffers + warm wire/preview)
    let clip_txt = b"hello CranOS clipboard payload";
    let clip_bin = [0x99u8; 64];
    let clip_offs = [
        MimeOfferingRef {
            mime: "text/plain;charset=utf-8",
            data: clip_txt,
        },
        MimeOfferingRef {
            mime: "image/png",
            data: &clip_bin,
        },
    ];
    let mut clip_wire = Vec::with_capacity(512);
    let mut clip_prev = String::with_capacity(128);
    let mut clip_hist = ClipboardHistory::new();
    for i in 0..16u64 {
        let _ = clip_hist
            .push_offering_refs_if_changed(
                "container-1",
                None,
                i,
                &[
                    MimeOfferingRef {
                        mime: "text/plain;charset=utf-8",
                        data: &[0x20 + i as u8; 64],
                    },
                    MimeOfferingRef {
                        mime: "image/png",
                        data: &[0x11; 64],
                    },
                ],
            )
            .unwrap();
    }
    let gate = ContainerClipboardGate::new(ClipboardPolicy::Auto);

    // 4. wifi::eapol warmup
    let EapolHandshakeFixtures {
        pmk,
        aa,
        spa,
        snonce,
        sta_rsn,
        m1,
        ..
    } = build_eapol_handshake_frames();
    let mut hs = FourWayHandshake::new(pmk, aa, spa, snonce, sta_rsn.clone(), sta_rsn);
    let mut m2_buf = Vec::with_capacity(256);
    let _ = hs.on_eapol_frame_into(&m1, &mut m2_buf).unwrap();
    let m1_ref = EapolKeyFrameRef::parse(&m1).unwrap();
    let dummy_kck = [0x42u8; 16];

    // 5. wifi::controller warmup
    let mut wctrl = WifiController::new(MockWifiHw::new(spa));
    wctrl.reserve_poll_scratch(8);
    let _ = wctrl.poll_once(100, || Ok([0; 32]));
    let mut eth_dst = Vec::with_capacity(64);

    // 6. wifi::profile warmup
    let mut wprof_store = WifiProfileStore::new();
    let wp = WifiProfile::from_psk("HomeWiFi", [0x11; 32], true).unwrap();
    wprof_store.upsert(wp.clone()).unwrap();
    let mut wprof_wire = Vec::with_capacity(256);
    let mut wprof_sum = String::with_capacity(128);
    let mut wprof_json = String::with_capacity(256);

    // 7. frame_pacer warmup
    let mut pacer = FramePacer::default();
    pacer
        .add_or_update_display(DisplaySpec {
            id: DisplayId(1),
            connector: String::from("eDP-1"),
            refresh_mhz: 120_000,
            vrr_range_mhz: None,
            vblank_phase_us: 0,
        })
        .unwrap();
    pacer
        .add_or_update_display(DisplaySpec {
            id: DisplayId(2),
            connector: String::from("HDMI-A-1"),
            refresh_mhz: 60_000,
            vrr_range_mhz: None,
            vblank_phase_us: 0,
        })
        .unwrap();
    let mut pacer_out = Vec::with_capacity(4);
    pacer.poll_due_presents_into(20_000, false, &mut pacer_out);

    // 8. usb_serial warmup
    let s_cfg = build_serial_config_descriptor(SerialChipset::Ftdi(FtdiVariant::Ft232r), 1, 64, 64);
    let (mut sdev, sh_ctrl, sh_data, _) =
        SerialReplayDevice::new(USB_VID_FTDI, USB_PID_FTDI_FT232R, 1, s_cfg, 0).unwrap();
    sdev.loopback_enabled = true;
    sdev.reserve_replay_capacity(256, 4096, 4096, 8, 64);
    let mut s_rx = [0u8; 64];
    let mut s_ctl = [0u8; 64];

    // 9. text_edit warmup
    let mut ed_text = String::with_capacity(256);
    ed_text.push_str("alpha beta");
    let mut ed = TextEdit::at_end(&ed_text);
    let mut ed_hid = String::with_capacity(1024);
    let mut ed_scratch = String::with_capacity(256);
    let mut ed_hist = History::default();
    let mut h_buf = String::with_capacity(256);
    h_buf.push_str("word");
    let mut h_ed = TextEdit::at_end(&h_buf);
    let te_rules = Rules {
        lines: 2,
        max: 240,
        secret: false,
    };
    let _ = ed_hist.key(
        &mut h_ed,
        &mut h_buf,
        EditKey::Char('a'),
        false,
        false,
        te_rules,
    );
    let _ = ed_hist.key(
        &mut h_ed,
        &mut h_buf,
        EditKey::Char('z'),
        false,
        true,
        te_rules,
    );
    let _ = ed_hist.key(
        &mut h_ed,
        &mut h_buf,
        EditKey::Char('y'),
        false,
        true,
        te_rules,
    );

    let (_, a_vr, b_vr) = measure_allocs(|| {
        let mut s = 0usize;
        for _ in 0..100u64 {
            bus.push_guest_rx_with(vgrant, &vbuf[..n_audio], |ev| {
                if let GuestEventRef::GameAudio { data, .. } = ev {
                    s ^= data.len();
                }
            })
            .unwrap();
            bus.send(vgrant, Message::Tracking(&tracking_payload))
                .unwrap();
            s ^= bus.drain_guest_tx_into(vgrant, &mut vtx_drained);
        }
        s
    });
    assert_eq!((a_vr, b_vr), (0, 0), "vr_bus must allocate (0, 0)");

    let (_, a_cs, b_cs) = measure_allocs(|| {
        let mut s = 0usize;
        for _ in 0..100u64 {
            choose_capture_target_into(
                &vols,
                Some(512 << 20),
                "screenshot",
                "cap.png",
                4096,
                &mut cap_target,
            )
            .unwrap();
            cap_store.alloc_unique_name_into(&mut cap_name, |seq, out| {
                out.push_str("cap-");
                let d = [
                    b'0' + ((seq / 100) % 10) as u8,
                    b'0' + ((seq / 10) % 10) as u8,
                    b'0' + (seq % 10) as u8,
                ];
                out.push_str(core::str::from_utf8(&d).unwrap());
                out.push_str(".png");
            });
            cap_store.complete_save_ref_into(
                "shot-001.png",
                pend.token,
                CaptureSaveOutcomeRef::Durable("/data0/Pictures/Screenshots/shot-001.png"),
                &mut cap_note,
            );
            cap_note.write_user_note("Saved", &mut cap_user);
            let sn = make_unique_short_name("cap.png", &cap_short);
            s ^= cap_target.full_path.len() + cap_user.len() + cap_name.len() + sn[0] as usize;
        }
        s
    });
    assert_eq!((a_cs, b_cs), (0, 0), "capture_storage must allocate (0, 0)");

    let (_, a_cl, b_cl) = measure_allocs(|| {
        let mut s = 0usize;
        for iter in 0..100u64 {
            encode_bundle_refs_into(&clip_offs, &mut clip_wire).unwrap();
            let refs = decode_bundle_refs(&clip_wire).unwrap();
            let (cg, _) = clip_hist
                .push_offering_refs_if_changed("container-1", None, iter, &clip_offs)
                .unwrap();
            clip_hist
                .current()
                .unwrap()
                .write_preview(24, &mut clip_prev);
            s ^= refs.len()
                + cg as usize
                + clip_prev.len()
                + gate.pending_delivery(cg).unwrap_or(0) as usize;
        }
        s
    });
    assert_eq!((a_cl, b_cl), (0, 0), "clipboard must allocate (0, 0)");

    let (_, a_ea, b_ea) = measure_allocs(|| {
        let mut s = 0usize;
        for _ in 0..100u64 {
            let parsed = EapolKeyFrameRef::parse(&m1).unwrap();
            parsed.serialize_into(Some(&dummy_kck), &mut m2_buf);
            let _ = m1_ref.verify_mic(&m2_buf, &dummy_kck);
            s ^= m2_buf.len();
        }
        s
    });
    assert_eq!((a_ea, b_ea), (0, 0), "wifi::eapol must allocate (0, 0)");

    let (_, a_wc, b_wc) = measure_allocs(|| {
        let mut s = 0usize;
        for iter in 0..100u64 {
            let _ = wctrl.poll_once(1_000 + iter * 10, || Ok([0; 32]));
            let _ = wctrl.pop_rx_eth_into(&mut eth_dst);
            s ^= wctrl.rx_queue_len() + wctrl.last_error_str().map_or(0, str::len);
        }
        s
    });
    assert_eq!(
        (a_wc, b_wc),
        (0, 0),
        "wifi::controller must allocate (0, 0)"
    );

    let (_, a_wp, b_wp) = measure_allocs(|| {
        let mut s = 0usize;
        for _ in 0..100u64 {
            let m = wprof_store.best_match_for_ssids(["Other", "HomeWiFi"]);
            wprof_store.encode_into(&mut wprof_wire).unwrap();
            wp.write_redacted_summary(&mut wprof_sum);
            wprof_store.write_redacted_json(&mut wprof_json);
            s ^= usize::from(m.is_some()) + wprof_wire.len() + wprof_sum.len() + wprof_json.len();
        }
        s
    });
    assert_eq!((a_wp, b_wp), (0, 0), "wifi::profile must allocate (0, 0)");

    let (_, a_fp, b_fp) = measure_allocs(|| {
        let mut s = 0usize;
        for iter in 0..100u64 {
            let ts = (iter + 2) * 20_000;
            pacer.poll_due_presents_with(ts, false, |g| s ^= g.vblank_seq as usize);
            pacer.poll_due_presents_into(ts + 17_000, false, &mut pacer_out);
            s ^= pacer_out.len();
        }
        s
    });
    assert_eq!((a_fp, b_fp), (0, 0), "frame_pacer must allocate (0, 0)");

    let (_, a_us, b_us) = measure_allocs(|| {
        let mut s = 0usize;
        for _ in 0..100u64 {
            let _ = sdev
                .usb_control(
                    sh_ctrl,
                    [0x40, 0x03, 0x1A, 0x00, 0x00, 0x00, 0, 0],
                    &[],
                    &mut s_ctl,
                )
                .unwrap();
            let _ = sdev.usb_bulk_out(sh_data, 0x02, b"OK").unwrap();
            let rn = sdev.usb_bulk_in(sh_data, 0x81, &mut s_rx).unwrap();
            s ^= rn;
        }
        s
    });
    assert_eq!((a_us, b_us), (0, 0), "usb_serial must allocate (0, 0)");

    let (sink, a_te, b_te) = measure_allocs(|| {
        let mut s = 0usize;
        for iter in 0..100u64 {
            let _ = ed.hidden_into(&ed_text, &mut ed_hid);
            let mut tmp_ed = ed;
            let _ = tmp_ed.paste_with_scratch(&mut ed_text, "clean", te_rules, &mut ed_scratch);
            if ed_text.len() > 200 {
                ed_text.truncate(10);
                ed = TextEdit::at_end(&ed_text);
            }
            // Alternate undo / redo (`Ctrl+Z` / `Ctrl+Y`) so History replays VecDeque slots with 0 allocs.
            let key = if iter % 2 == 0 {
                EditKey::Char('z')
            } else {
                EditKey::Char('y')
            };
            let _ = ed_hist.key(&mut h_ed, &mut h_buf, key, false, true, te_rules);
            s ^= ed_hid.len() + h_buf.len();
        }
        s
    });
    assert_eq!((a_te, b_te), (0, 0), "text_edit must allocate (0, 0)");
    black_box(sink);
}

#[test]
fn adversarial_650_plus_probes_across_all_nine_modules() {
    let mut rejected = 0usize;

    // A. vr_bus malformed headers/haptics/state/capacity (80 probes)
    let vg = ClientGrant {
        service_generation: 1,
        client_generation: 3,
    };
    let mut bus = VrBus::new();
    bus.register_client(vg).unwrap();
    for i in 0..80usize {
        assert_eq!(
            frame_len(&[b'B', b'A', b'D', b'!', 1, 0, 1, 0, 0, 0, 0, 0]),
            Err(BusError::InvalidFrame)
        );
        assert!(
            Message::Haptic {
                hand: (i % 3 + 2) as u8,
                duration_s: f32::NAN,
                freq: 100.0,
                amplitude: 0.5,
            }
            .encoded_len()
            .is_err()
        );
        assert!(matches!(
            bus.push_guest_rx(vg, b"GARBAGE_BYTES_NOT_CVRB"),
            Err(BusError::InvalidFrame)
        ));
        rejected += 3;
    }

    // B. capture_storage path traversal, low ESP headroom, oversized capture (90 probes)
    let mut target = CaptureTarget::default();
    for i in 0..45usize {
        assert!(!is_safe_capture_filename("../evil.png"));
        assert!(!is_safe_capture_filename("sub/file.png"));
        assert!(!is_safe_capture_filename("a..b.png"));
        assert!(classify_capture_file("WIFI.BAK", false).is_none());
        assert!(
            choose_capture_target_into(
                &[],
                Some(ESP_CAPTURE_HEADROOM_BYTES - 1),
                "screenshot",
                "shot.png",
                4096 + i as u64,
                &mut target,
            )
            .is_err()
        );
        rejected += 5;
    }

    // C. clipboard malformed CLP1 & manual approval safety (90 probes)
    let mut gate = ContainerClipboardGate::new(ClipboardPolicy::Manual);
    gate.note_exported(1);
    for i in 0..45usize {
        assert!(decode_bundle_refs(b"BAD1\x01\x00\x00\x00").is_err());
        assert!(decode_bundle_refs(b"CLP1\x00\x00\x00\x00").is_err());
        assert!(encode_bundle_into(&[], &mut Vec::new()).is_err());
        assert!(gate.approve(i as u64 + 1, i as u64 + 2).is_err());
        assert!(gate.pending_delivery(i as u64 + 2).is_none());
        rejected += 5;
    }

    // D. wifi::eapol malformed descriptor, zero nonce, bad MIC, replay regression (90 probes)
    let EapolHandshakeFixtures {
        pmk,
        aa,
        spa,
        snonce,
        sta_rsn,
        m1,
        mut m3,
        ..
    } = build_eapol_handshake_frames();
    for i in 0..45usize {
        assert!(EapolKeyFrameRef::parse(&m1[..50]).is_none());
        let mut hs = FourWayHandshake::new(pmk, aa, spa, snonce, sta_rsn.clone(), sta_rsn.clone());
        let mut zero_m1 = m1.clone();
        zero_m1[17..49].fill(0);
        assert_eq!(
            hs.on_eapol_frame_into(&zero_m1, &mut Vec::new()),
            Err(HandshakeError::NonceMismatch)
        );
        let _ = hs.on_eapol_frame_into(&m1, &mut Vec::new()).unwrap();
        let idx = 81 + (i % 16);
        m3[idx] ^= 0x55;
        assert_eq!(
            hs.on_eapol_frame_into(&m3, &mut Vec::new()),
            Err(HandshakeError::InvalidMic)
        );
        m3[idx] ^= 0x55;
        rejected += 3;
    }

    // E. wifi::controller unprotected RX drop & TX closed refusal (60 probes)
    let mut ctrl = WifiController::new(MockWifiHw::new(spa));
    let prof = WifiProfile::from_psk("SecNet", pmk, false).unwrap();
    ctrl.connect(prof, snonce, 100);
    for _ in 0..30usize {
        assert!(!ctrl.send_eth_frame(b"plaintext_not_allowed"));
        ctrl.hw_mut().rx_events.push(WifiRxEvent::EthData {
            frame: vec![1, 2, 3, 4],
            was_protected: false,
        });
        let _ = ctrl.poll_once(200, || Ok(snonce));
        assert!(ctrl.pop_rx_eth().is_none());
        rejected += 2;
    }

    // F. wifi::profile bad SSIDs, corrupt CRNWIF01 CRC & truncated bodies (80 probes)
    let mut store = WifiProfileStore::new();
    store
        .upsert(WifiProfile::open("SafeNet", true).unwrap())
        .unwrap();
    let valid_enc = store.encode().unwrap();
    for i in 0..40usize {
        assert!(validate_ssid("").is_err());
        assert!(validate_ssid("bad\nssid").is_err());
        let mut bad = valid_enc.clone();
        let idx = i % bad.len();
        bad[idx] ^= 0xFF;
        assert!(WifiProfileStore::decode(&bad).is_err());
        rejected += 3;
    }

    // G. frame_pacer invalid specs, quota limit & unknown display (70 probes)
    let mut fp = FramePacer::default();
    for i in 0..MAX_PACED_DISPLAYS {
        fp.add_or_update_display(DisplaySpec {
            id: DisplayId(i as u32),
            connector: format!("DP-{i}"),
            refresh_mhz: 60_000,
            vrr_range_mhz: None,
            vblank_phase_us: 0,
        })
        .unwrap();
    }
    for i in 0..35usize {
        assert_eq!(
            fp.add_or_update_display(DisplaySpec {
                id: DisplayId(99 + i as u32),
                connector: String::from("DP-EXTRA"),
                refresh_mhz: 60_000,
                vrr_range_mhz: None,
                vblank_phase_us: 0,
            }),
            Err(DisplayError::DisplayLimitExceeded)
        );
        assert_eq!(
            fp.mark_display_dirty(DisplayId(999), None),
            Err(DisplayError::UnknownDisplay(DisplayId(999)))
        );
        rejected += 2;
    }

    // H. usb_serial unauthorized grants, wrong endpoints & oversized bulk buffers (80 probes)
    let cfg = build_serial_config_descriptor(SerialChipset::Cp210x, 1, 64, 64);
    let (mut dev, ctrl_h, data_h, _) =
        SerialReplayDevice::new(USB_VID_SILABS, USB_PID_CP2102, 5, cfg, 0).unwrap();
    let mut huge = vec![0u8; USB_MAX_BULK_LEN + 1];
    for _ in 0..40usize {
        assert!(
            dev.usb_control(
                GrantHandle::new(9, 9),
                [0x41, 0, 1, 0, 0, 0, 0, 0],
                &[],
                &mut []
            )
            .is_err()
        );
        assert!(dev.usb_bulk_in(data_h, 0x81, &mut huge).is_err());
        assert!(
            dev.usb_control(ctrl_h, [0x00, 9, 1, 0, 0, 0, 0, 0], &[], &mut [])
                .is_err()
        );
        rejected += 3;
    }

    // I. text_edit mid-UTF8 bounds, secret copy lock & max budget clipping (80 probes)
    let sec_rules = Rules {
        lines: 1,
        max: 8,
        secret: true,
    };
    let mut sec_text = String::from("secret!");
    let mut sec_ed = TextEdit::selecting(&sec_text, 0..7);
    let mut sec_hist = History::default();
    for _ in 0..40usize {
        assert_eq!(
            sec_ed.key(&mut sec_text, EditKey::Char('c'), false, true, sec_rules),
            Reply::Used
        );
        assert_eq!(
            sec_hist.key(
                &mut sec_ed,
                &mut sec_text,
                EditKey::Char('z'),
                false,
                true,
                sec_rules
            ),
            Reply::Used
        );
        rejected += 2;
    }

    assert!(rejected >= 650, "expected >= 650 probes, got {rejected}");
}

#[test]
fn paired_abab_release_benchmarks() {
    // 1. vr_bus: push_guest_rx+pop_event vs push_guest_rx_with
    let vg = ClientGrant {
        service_generation: 1,
        client_generation: 2,
    };
    let mut bus_a = VrBus::new();
    let mut bus_b = VrBus::new();
    bus_a.register_client(vg).unwrap();
    bus_b.register_client(vg).unwrap();
    let g_attach = GameAttach {
        name: String::from("Beat"),
        eye_w: 1680,
        eye_h: 1920,
        fps: 120,
        codec: Codec::Hevc,
    };
    let mut tmp = [0u8; 512];
    for m in [Message::Hello, Message::GameAttach(&g_attach)] {
        let n = m.encode_into_slice(&mut tmp).unwrap();
        bus_a.push_guest_rx(vg, &tmp[..n]).unwrap();
        let _ = bus_a.pop_event(vg);
        bus_b.push_guest_rx_with(vg, &tmp[..n], |_| {}).unwrap();
    }
    let audio_p = [0xAAu8; 256];
    let n_aud = Message::GameAudio {
        format: AudioFormat::Pcm16,
        sequence: 1,
        data: &audio_p,
    }
    .encode_into_slice(&mut tmp)
    .unwrap();
    let aud_wire = &tmp[..n_aud];
    let (_, al_vr_a, _) = measure_allocs(|| {
        bus_a.push_guest_rx(vg, aud_wire).unwrap();
        match bus_a.pop_event(vg).unwrap() {
            GuestEvent::GameAudio { data, .. } => data.len(),
            _ => 0,
        }
    });
    let (_, al_vr_b, _) = measure_allocs(|| {
        let mut s = 0usize;
        bus_b
            .push_guest_rx_with(vg, aud_wire, |ev| {
                if let GuestEventRef::GameAudio { data, .. } = ev {
                    s = data.len();
                }
            })
            .unwrap();
        s
    });
    let (vr_a, vr_b, vr_sp) = measure_paired_bench(
        20_000,
        || {
            bus_a.push_guest_rx(vg, black_box(aud_wire)).unwrap();
            match bus_a.pop_event(vg).unwrap() {
                GuestEvent::GameAudio { data, .. } => black_box(data.len()),
                _ => 0,
            }
        },
        || {
            let mut s = 0usize;
            bus_b
                .push_guest_rx_with(vg, black_box(aud_wire), |ev| {
                    if let GuestEventRef::GameAudio { data, .. } = ev {
                        s = data.len();
                    }
                })
                .unwrap();
            black_box(s)
        },
    );

    // 2. capture_storage: target + complete_save + user_note vs *_into + ref
    let vols = [WritableVolumeInfo {
        mount: String::from("/data0"),
        label: String::from("CRANOS_DATA"),
        disk_idx: 1,
        part_num: 1,
        free_bytes: 256 << 20,
        total_bytes: 512 << 20,
        is_esp: false,
    }];
    let mut cstore_a = CaptureStore::new();
    let pend_a = cstore_a
        .stage_capture(
            String::from("shot.png"),
            "image/png",
            "screenshot",
            vec![1; 64],
            1,
        )
        .unwrap();
    let mut cstore_b = CaptureStore::new();
    let pend_b = cstore_b
        .stage_capture(
            String::from("shot.png"),
            "image/png",
            "screenshot",
            vec![1; 64],
            1,
        )
        .unwrap();
    let mut ctgt = CaptureTarget::default();
    let mut cnote = SavedCaptureNote::default();
    choose_capture_target_into(
        &vols,
        Some(512 << 20),
        "screenshot",
        "shot-new.png",
        4096,
        &mut ctgt,
    )
    .unwrap();
    cstore_b.complete_save_ref_into(
        "shot.png",
        pend_b.token,
        CaptureSaveOutcomeRef::Durable("/data0/Pictures/Screenshots/shot.png"),
        &mut cnote,
    );
    let mut cuser = String::with_capacity(128);
    cnote.write_user_note("Saved", &mut cuser);
    let (_, al_cs_a, _) = measure_allocs(|| {
        let t = choose_capture_target(&vols, Some(512 << 20), "screenshot", "shot-new.png", 4096)
            .unwrap();
        let n = cstore_a.complete_save(
            "shot.png",
            pend_a.token,
            CaptureSaveOutcome::Durable(String::from("/data0/Pictures/Screenshots/shot.png")),
        );
        let u = n.user_note("Saved");
        t.full_path.len() + u.len()
    });
    let (_, al_cs_b, _) = measure_allocs(|| {
        choose_capture_target_into(
            &vols,
            Some(512 << 20),
            "screenshot",
            "shot-new.png",
            4096,
            &mut ctgt,
        )
        .unwrap();
        cstore_b.complete_save_ref_into(
            "shot.png",
            pend_b.token,
            CaptureSaveOutcomeRef::Durable("/data0/Pictures/Screenshots/shot.png"),
            &mut cnote,
        );
        cnote.write_user_note("Saved", &mut cuser);
        ctgt.full_path.len() + cuser.len()
    });
    let (cs_a, cs_b, cs_sp) = measure_paired_bench(
        20_000,
        || {
            let t = choose_capture_target(
                black_box(&vols),
                Some(512 << 20),
                "screenshot",
                black_box("shot-new.png"),
                4096,
            )
            .unwrap();
            let n = cstore_a.complete_save(
                "shot.png",
                pend_a.token,
                CaptureSaveOutcome::Durable(String::from("/data0/Pictures/Screenshots/shot.png")),
            );
            let u = n.user_note("Saved");
            black_box((&t, &u));
            t.full_path.len() + u.len()
        },
        || {
            choose_capture_target_into(
                black_box(&vols),
                Some(512 << 20),
                "screenshot",
                black_box("shot-new.png"),
                4096,
                &mut ctgt,
            )
            .unwrap();
            cstore_b.complete_save_ref_into(
                "shot.png",
                pend_b.token,
                CaptureSaveOutcomeRef::Durable("/data0/Pictures/Screenshots/shot.png"),
                &mut cnote,
            );
            cnote.write_user_note("Saved", &mut cuser);
            black_box((&ctgt, &cuser));
            ctgt.full_path.len() + cuser.len()
        },
    );

    // 3. clipboard: ring push + wire encode/decode + preview
    let mut ha = ClipboardHistory::new();
    let mut hb = ClipboardHistory::new();
    for i in 0..16u64 {
        let p = [i as u8; 64];
        let r = [MimeOfferingRef {
            mime: "text/plain;charset=utf-8",
            data: &p,
        }];
        let _ = hb
            .push_offering_refs_if_changed("app", None, i, &r)
            .unwrap();
    }
    let mut clip_wire = Vec::with_capacity(256);
    let mut clip_prev = String::with_capacity(64);
    let mut seq_ca = 100u64;
    let mut seq_cb = 100u64;
    let mut pay_a = [0x41u8; 64];
    let mut pay_b = [0x41u8; 64];
    let (_, al_cl_a, _) = measure_allocs(|| {
        seq_ca += 1;
        pay_a[0] = (seq_ca & 0xFF) as u8;
        let offs = vec![MimeOffering {
            mime: String::from("text/plain;charset=utf-8"),
            data: pay_a.to_vec(),
        }];
        let wire = encode_bundle(&offs).unwrap();
        let dec = decode_bundle(&wire).unwrap();
        let g = ha
            .push_offerings(String::from("app"), None, seq_ca, dec)
            .unwrap();
        let pr = ha.current().unwrap().preview(20);
        g as usize + pr.len()
    });
    let (_, al_cl_b, _) = measure_allocs(|| {
        seq_cb += 1;
        pay_b[0] = (seq_cb & 0xFF) as u8;
        let r = [MimeOfferingRef {
            mime: "text/plain;charset=utf-8",
            data: &pay_b,
        }];
        encode_bundle_refs_into(&r, &mut clip_wire).unwrap();
        let dec = decode_bundle_refs(&clip_wire).unwrap();
        let (g, _) = hb
            .push_offering_refs_if_changed("app", None, seq_cb, dec.as_slice())
            .unwrap();
        hb.current().unwrap().write_preview(20, &mut clip_prev);
        g as usize + clip_prev.len()
    });
    let (cl_a, cl_b, cl_sp) = measure_paired_bench(
        10_000,
        || {
            seq_ca += 1;
            pay_a[0] = (seq_ca & 0xFF) as u8;
            let offs = vec![MimeOffering {
                mime: String::from("text/plain;charset=utf-8"),
                data: pay_a.to_vec(),
            }];
            let wire = encode_bundle(&offs).unwrap();
            let dec = decode_bundle(&wire).unwrap();
            let g = ha
                .push_offerings(String::from("app"), None, seq_ca, dec)
                .unwrap();
            let pr = ha.current().unwrap().preview(20);
            black_box((g, &pr));
            g as usize + pr.len()
        },
        || {
            seq_cb += 1;
            pay_b[0] = (seq_cb & 0xFF) as u8;
            let r = [MimeOfferingRef {
                mime: "text/plain;charset=utf-8",
                data: &pay_b,
            }];
            encode_bundle_refs_into(&r, &mut clip_wire).unwrap();
            let dec = decode_bundle_refs(&clip_wire).unwrap();
            let (g, _) = hb
                .push_offering_refs_if_changed("app", None, seq_cb, dec.as_slice())
                .unwrap();
            hb.current().unwrap().write_preview(20, &mut clip_prev);
            black_box((g, &clip_prev));
            g as usize + clip_prev.len()
        },
    );

    // 4. wifi::eapol: parse + serialize vs EapolKeyFrameRef + serialize_into
    let EapolHandshakeFixtures { m3, .. } = build_eapol_handshake_frames();
    let mut eap_out = Vec::with_capacity(256);
    EapolKeyFrameRef::parse(&m3)
        .unwrap()
        .serialize_into(None, &mut eap_out);
    let (_, al_ea_a, _) = measure_allocs(|| {
        let f = EapolKeyFrame::parse(&m3).unwrap();
        let w = f.serialize(None);
        w.len()
    });
    let (_, al_ea_b, _) = measure_allocs(|| {
        let f = EapolKeyFrameRef::parse(&m3).unwrap();
        f.serialize_into(None, &mut eap_out);
        eap_out.len()
    });
    let (ea_a, ea_b, ea_sp) = measure_paired_bench(
        20_000,
        || {
            let f = EapolKeyFrame::parse(black_box(&m3)).unwrap();
            let w = f.serialize(None);
            black_box(&w);
            w.len()
        },
        || {
            let f = EapolKeyFrameRef::parse(black_box(&m3)).unwrap();
            f.serialize_into(None, &mut eap_out);
            black_box(&eap_out);
            eap_out.len()
        },
    );

    // 5. wifi::controller: poll_once + last_error_str (recycled scratch, 0 alloc) vs unrecycled Vec + last_error()
    let mut ctrl_a = WifiController::new(MockWifiHw::new([0x02; 6]));
    ctrl_a
        .hw_mut()
        .rx_events
        .push(WifiRxEvent::HwError(String::from("radio link busy")));
    let _ = ctrl_a.poll_once(1, || Ok([0; 32]));

    let mut ctrl_b = WifiController::new(MockWifiHw::new([0x02; 6]));
    ctrl_b.reserve_poll_scratch(16);
    ctrl_b
        .hw_mut()
        .rx_events
        .push(WifiRxEvent::HwError(String::from("radio link busy")));
    let _ = ctrl_b.poll_once(1, || Ok([0; 32]));

    let (_, al_wc_a, _) = measure_allocs(|| {
        let mut events: Vec<WifiRxEvent> = Vec::new();
        ctrl_a.hw_mut().rx_events.push(WifiRxEvent::ScanComplete);
        ctrl_a.hw_mut().poll_events(&mut events);
        let e = ctrl_a.last_error();
        events.len() + e.map_or(0, |s| s.len())
    });
    let (_, al_wc_b, _) = measure_allocs(|| {
        ctrl_b.hw_mut().rx_events.push(WifiRxEvent::ScanComplete);
        let scan = ctrl_b.poll_once(100, || Ok([0; 32]));
        let e = ctrl_b.last_error_str();
        usize::from(scan) + e.map_or(0, str::len)
    });
    let (wc_a, wc_b, wc_sp) = measure_paired_bench(
        20_000,
        || {
            let mut events: Vec<WifiRxEvent> = Vec::new();
            ctrl_a.hw_mut().rx_events.push(WifiRxEvent::ScanComplete);
            ctrl_a.hw_mut().poll_events(&mut events);
            let e = ctrl_a.last_error();
            black_box((&events, &e));
            events.len() + e.map_or(0, |s| s.len())
        },
        || {
            ctrl_b.hw_mut().rx_events.push(WifiRxEvent::ScanComplete);
            let scan = ctrl_b.poll_once(100, || Ok([0; 32]));
            let e = ctrl_b.last_error_str();
            black_box((scan, e));
            usize::from(scan) + e.map_or(0, str::len)
        },
    );

    // 6. wifi::profile: best_match + encode + summary + json vs zero-alloc paths
    let mut wstore = WifiProfileStore::new();
    let wp = WifiProfile::from_psk("Home\"Net\\5G", [0x11; 32], true).unwrap();
    wstore.upsert(wp.clone()).unwrap();
    let ssids = ["Coffee", "Office", "Home\"Net\\5G"];
    let mut wp_bin = Vec::with_capacity(256);
    let mut wp_sum = String::with_capacity(128);
    let mut wp_js = String::with_capacity(256);
    let (_, al_wp_a, _) = measure_allocs(|| {
        let m = ssids.to_vec();
        let e = wstore.encode().unwrap();
        let s = wp.redacted_summary();
        let j = wstore.redacted_json();
        m.len() + e.len() + s.len() + j.len()
    });
    let (_, al_wp_b, _) = measure_allocs(|| {
        let m = wstore.best_match_for_ssids(ssids).is_some();
        wstore.encode_into(&mut wp_bin).unwrap();
        wp.write_redacted_summary(&mut wp_sum);
        wstore.write_redacted_json(&mut wp_js);
        usize::from(m) + wp_bin.len() + wp_sum.len() + wp_js.len()
    });
    let (wp_a, wp_b, wp_sp) = measure_paired_bench(
        5_000,
        || {
            let e = wstore.encode().unwrap();
            let s = wp.redacted_summary();
            let j = wstore.redacted_json();
            black_box((&e, &s, &j));
            e.len() + s.len() + j.len()
        },
        || {
            let m = wstore.best_match_for_ssids(ssids).is_some();
            wstore.encode_into(&mut wp_bin).unwrap();
            wp.write_redacted_summary(&mut wp_sum);
            wstore.write_redacted_json(&mut wp_js);
            black_box((m, &wp_bin, &wp_sum, &wp_js));
            usize::from(m) + wp_bin.len() + wp_sum.len() + wp_js.len()
        },
    );

    // 7. frame_pacer: poll_due_presents vs poll_due_presents_with (8 displays)
    let mut fp_a = FramePacer::default();
    let mut fp_b = FramePacer::default();
    for slot in 0..4u32 {
        for fp in [&mut fp_a, &mut fp_b] {
            fp.add_or_update_display(DisplaySpec {
                id: DisplayId(slot),
                connector: format!("DP-{slot}"),
                refresh_mhz: 120_000,
                vrr_range_mhz: None,
                vblank_phase_us: 0,
            })
            .unwrap();
        }
    }
    let mut ts_fa = 10_000u64;
    let mut ts_fb = 10_000u64;
    let (_, al_fp_a, _) = measure_allocs(|| {
        ts_fa += 10_000;
        let g = fp_a.poll_due_presents(ts_fa, false);
        g.len()
    });
    let (_, al_fp_b, _) = measure_allocs(|| {
        ts_fb += 10_000;
        let mut c = 0usize;
        fp_b.poll_due_presents_with(ts_fb, false, |g| c += g.vblank_seq as usize);
        c
    });
    let (fp_a_ns, fp_b_ns, fp_sp) = measure_paired_bench(
        10_000,
        || {
            ts_fa += 10_000;
            let g = fp_a.poll_due_presents(ts_fa, false);
            black_box(&g);
            g.len()
        },
        || {
            ts_fb += 10_000;
            let mut c = 0usize;
            fp_b.poll_due_presents_with(ts_fb, false, |g| c ^= g.vblank_seq as usize);
            black_box(c)
        },
    );

    // 8. usb_serial: EP0 control + FTDI bulk loopback (allocating wire vs pooled zero-alloc)
    let scfg_a =
        build_serial_config_descriptor(SerialChipset::Ftdi(FtdiVariant::Ft232r), 1, 64, 64);
    let scfg_b = scfg_a.clone();
    let (mut sd_a, sc_a, sd_h_a, _) =
        SerialReplayDevice::new(USB_VID_FTDI, USB_PID_FTDI_FT232R, 1, scfg_a, 0).unwrap();
    let (mut sd_b, sc_b, sd_h_b, _) =
        SerialReplayDevice::new(USB_VID_FTDI, USB_PID_FTDI_FT232R, 2, scfg_b, 0).unwrap();
    sd_b.loopback_enabled = true;
    sd_a.reserve_replay_capacity(30_000, 512_000, 512_000, 0, 0);
    sd_b.reserve_replay_capacity(30_000, 512_000, 512_000, 8, 64);
    let mut ctl_buf_a = [0u8; 64];
    let mut ctl_buf_b = [0u8; 64];
    let mut rx_a = [0u8; 64];
    let mut rx_b = [0u8; 64];
    let (_, al_us_a, _) = measure_allocs(|| {
        let _ = sd_a
            .usb_control(
                sc_a,
                [0x40, 0x03, 0x1A, 0x00, 0, 0, 0, 0],
                &[],
                &mut ctl_buf_a,
            )
            .unwrap();
        let _ = sd_a.usb_bulk_out(sd_h_a, 0x02, b"PINGPONG").unwrap();
        let wire = ftdi_encode_rx_packet(0x01, 0x60, b"PINGPONG");
        sd_a.enqueue_in(SerialReplayStep::RxRawWire(wire));
        sd_a.usb_bulk_in(sd_h_a, 0x81, &mut rx_a).unwrap()
    });
    let (_, al_us_b, _) = measure_allocs(|| {
        let _ = sd_b
            .usb_control(
                sc_b,
                [0x40, 0x03, 0x1A, 0x00, 0, 0, 0, 0],
                &[],
                &mut ctl_buf_b,
            )
            .unwrap();
        let _ = sd_b.usb_bulk_out(sd_h_b, 0x02, b"PINGPONG").unwrap();
        sd_b.usb_bulk_in(sd_h_b, 0x81, &mut rx_b).unwrap()
    });
    let (us_a, us_b, us_sp) = measure_paired_bench(
        5_000,
        || {
            let _ = sd_a
                .usb_control(
                    sc_a,
                    [0x40, 0x03, 0x1A, 0x00, 0, 0, 0, 0],
                    &[],
                    &mut ctl_buf_a,
                )
                .unwrap();
            let _ = sd_a.usb_bulk_out(sd_h_a, 0x02, b"PINGPONG").unwrap();
            let wire = ftdi_encode_rx_packet(0x01, 0x60, b"PINGPONG");
            sd_a.enqueue_in(SerialReplayStep::RxRawWire(wire));
            let n = sd_a.usb_bulk_in(sd_h_a, 0x81, &mut rx_a).unwrap();
            black_box(&rx_a[..n]);
            n
        },
        || {
            let _ = sd_b
                .usb_control(
                    sc_b,
                    [0x40, 0x03, 0x1A, 0x00, 0, 0, 0, 0],
                    &[],
                    &mut ctl_buf_b,
                )
                .unwrap();
            let _ = sd_b.usb_bulk_out(sd_h_b, 0x02, b"PINGPONG").unwrap();
            let n = sd_b.usb_bulk_in(sd_h_b, 0x81, &mut rx_b).unwrap();
            black_box(&rx_b[..n]);
            n
        },
    );

    // 9. text_edit: hidden + paste vs hidden_into + paste_with_scratch
    let sample = "alpha_0123456789_beta_secret_token_9876543210_gamma_delta_epsilon_zeta_eta_theta_iota_012345";
    let paste_sample = "line1\r\nline2\tline3\r\nline4\tline5\r\nline6\tline7";
    let t_ed = TextEdit::at_end(sample);
    let mut hid_out = String::with_capacity(512);
    let mut paste_buf_a = String::with_capacity(128);
    let mut paste_buf_b = String::with_capacity(128);
    let mut scratch = String::with_capacity(128);
    let prules = Rules {
        lines: 4,
        max: 120,
        secret: false,
    };
    let (_, al_te_a, _) = measure_allocs(|| {
        let (h, _) = t_ed.hidden(sample);
        let mut pe = TextEdit::default();
        paste_buf_a.clear();
        let _ = pe.paste(&mut paste_buf_a, paste_sample, prules);
        h.len() + paste_buf_a.len()
    });
    let (_, al_te_b, _) = measure_allocs(|| {
        let _ = t_ed.hidden_into(sample, &mut hid_out);
        let mut pe = TextEdit::default();
        paste_buf_b.clear();
        let _ = pe.paste_with_scratch(&mut paste_buf_b, paste_sample, prules, &mut scratch);
        hid_out.len() + paste_buf_b.len()
    });
    let (te_a, te_b, te_sp) = measure_paired_bench(
        50_000,
        || {
            let (h, _) = t_ed.hidden(black_box(sample));
            let mut pe = TextEdit::default();
            paste_buf_a.clear();
            let _ = pe.paste(&mut paste_buf_a, black_box(paste_sample), prules);
            black_box((&h, &paste_buf_a));
            h.len() + paste_buf_a.len()
        },
        || {
            let _ = t_ed.hidden_into(black_box(sample), &mut hid_out);
            let mut pe = TextEdit::default();
            paste_buf_b.clear();
            let _ = pe.paste_with_scratch(
                &mut paste_buf_b,
                black_box(paste_sample),
                prules,
                &mut scratch,
            );
            black_box((&hid_out, &paste_buf_b));
            hid_out.len() + paste_buf_b.len()
        },
    );

    println!(
        "\n=== Stream 229 Paired ABAB (--release) Benchmark Summary ===\n\
         1. vr_bus (rx+audio decode):     {vr_a:.0} ns ({al_vr_a} allocs) -> {vr_b:.0} ns ({al_vr_b} allocs) | {vr_sp:.2}x\n\
         2. capture_storage (tgt+save):   {cs_a:.0} ns ({al_cs_a} allocs) -> {cs_b:.0} ns ({al_cs_b} allocs) | {cs_sp:.2}x\n\
         3. clipboard (wire+ring+prev):   {cl_a:.0} ns ({al_cl_a} allocs) -> {cl_b:.0} ns ({al_cl_b} allocs) | {cl_sp:.2}x\n\
         4. wifi::eapol (parse+ser):      {ea_a:.0} ns ({al_ea_a} allocs) -> {ea_b:.0} ns ({al_ea_b} allocs) | {ea_sp:.2}x\n\
         5. wifi::controller (poll):      {wc_a:.0} ns ({al_wc_a} allocs) -> {wc_b:.0} ns ({al_wc_b} allocs) | {wc_sp:.2}x\n\
         6. wifi::profile (enc+sum+json): {wp_a:.0} ns ({al_wp_a} allocs) -> {wp_b:.0} ns ({al_wp_b} allocs) | {wp_sp:.2}x\n\
         7. frame_pacer (4x display):     {fp_a_ns:.0} ns ({al_fp_a} allocs) -> {fp_b_ns:.0} ns ({al_fp_b} allocs) | {fp_sp:.2}x\n\
         8. usb_serial (ctrl+ftdi bulk):  {us_a:.0} ns ({al_us_a} allocs) -> {us_b:.0} ns ({al_us_b} allocs) | {us_sp:.2}x\n\
         9. text_edit (hidden+paste):     {te_a:.0} ns ({al_te_a} allocs) -> {te_b:.0} ns ({al_te_b} allocs) | {te_sp:.2}x"
    );

    assert_eq!(al_vr_b, 0);
    assert_eq!(al_cs_b, 0);
    assert_eq!(al_cl_b, 0);
    assert_eq!(al_ea_b, 0);
    assert_eq!(al_wc_b, 0);
    assert_eq!(al_wp_b, 0);
    assert_eq!(al_fp_b, 0);
    assert_eq!(al_us_b, 0);
    assert_eq!(al_te_b, 0);
}
