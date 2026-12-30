use cranos_runtime::wifi::crypto::{
    Aes128, Sha1, aes_key_unwrap, aes_key_wrap, ccmp_decrypt, ccmp_encrypt, derive_ptk,
    pbkdf2_hmac_sha1_psk,
};
use cranos_runtime::wifi::eapol::{
    EAPOL_DESC_TYPE_RSN, EapolKeyFrame, FourWayHandshake, HandshakeError, HandshakeOutput,
    KEY_INFO_ACK, KEY_INFO_ENC_KEY_DATA, KEY_INFO_INSTALL, KEY_INFO_MIC, KEY_INFO_PAIRWISE,
    KEY_INFO_SECURE, KEY_INFO_VERSION_HMAC_SHA1_AES,
};
use cranos_runtime::wifi::frame::{
    AKM_PSK, AKM_SAE, CIPHER_CCMP_128, CIPHER_TKIP, FC_FROM_DS, FC_SUBTYPE_ASSOC_RESP,
    FC_SUBTYPE_AUTH, FC_SUBTYPE_BEACON, FC_SUBTYPE_DEAUTH, FC_SUBTYPE_QOS_DATA, FC_TYPE_DATA,
    FC_TYPE_MGMT, LLC_SNAP_HDR, RsnInfo, SecurityKind, channel_to_freq_mhz,
    decap_80211_data_to_eth, decap_80211_data_to_eth_frames, encap_eth_to_80211_data,
    freq_mhz_to_channel, is_dfs_channel, parse_beacon_or_probe,
};
use cranos_runtime::wifi::mlme::{
    AUTH_TIMEOUT_NS, HANDSHAKE_TIMEOUT_NS, INITIAL_BACKOFF_NS, MAX_BACKOFF_NS, MlmeAction,
    MlmeState, SCAN_TIMEOUT_NS, WifiMlme,
};
use cranos_runtime::wifi::profile::{WifiProfile, WifiProfileStore};

fn hex_decode(s: &str) -> Vec<u8> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(clean.len().is_multiple_of(2));
    (0..clean.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&clean[i..i + 2], 16).unwrap())
        .collect()
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use core::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn build_test_beacon(
    bssid: [u8; 6],
    ssid: &str,
    channel: u8,
    privacy: bool,
    rsn_ie: Option<&[u8]>,
) -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(&(FC_TYPE_MGMT | FC_SUBTYPE_BEACON).to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&[0xFF; 6]); // DA
    f.extend_from_slice(&bssid); // SA
    f.extend_from_slice(&bssid); // BSSID
    f.extend_from_slice(&0u16.to_le_bytes()); // seq
    f.extend_from_slice(&0u64.to_le_bytes()); // timestamp
    f.extend_from_slice(&100u16.to_le_bytes()); // beacon interval
    let cap: u16 = 0x0401 | if privacy { 0x0010 } else { 0 };
    f.extend_from_slice(&cap.to_le_bytes());
    // SSID IE
    f.push(0);
    f.push(ssid.len() as u8);
    f.extend_from_slice(ssid.as_bytes());
    // Supported Rates
    f.push(1);
    f.push(4);
    f.extend_from_slice(&[0x8C, 0x12, 0x98, 0x24]);
    // DS Channel IE (for 2.4 GHz) or HT Operation IE 61 (for 5 GHz)
    if channel <= 14 {
        f.push(3);
        f.push(1);
        f.push(channel);
    } else {
        f.push(61);
        f.push(22);
        f.push(channel);
        f.extend_from_slice(&[0u8; 21]);
    }
    if let Some(rsn) = rsn_ie {
        f.extend_from_slice(rsn);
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

fn pad_key_data_for_aes_kw(mut data: Vec<u8>) -> Vec<u8> {
    if !data.len().is_multiple_of(8) || data.len() < 16 {
        data.push(0xDD);
        while !data.len().is_multiple_of(8) || data.len() < 16 {
            data.push(0x00);
        }
    }
    data
}

#[test]
fn crypto_vectors_match_ieee80211i_and_rfc3394_and_rfc3610() {
    // FIPS 180-4 SHA-1("abc")
    assert_eq!(
        Sha1::digest(b"abc"),
        hex_decode("a9993e364706816aba3e25717850c26c9cd0d89d").as_slice()
    );

    // IEEE 802.11i PBKDF2-HMAC-SHA1 (4096 rounds) official test vectors
    assert_eq!(
        pbkdf2_hmac_sha1_psk(b"password", b"IEEE"),
        hex_decode("f42c6fc52df0ebef9ebb4b90b38a5f902e83fe1b135a70e23aed762e9710a12e").as_slice()
    );
    assert_eq!(
        pbkdf2_hmac_sha1_psk(b"ThisIsAPassword", b"ThisIsASSID"),
        hex_decode("0dc0d6eb90555ed6419756b9a15ec3e3209b63df707dd508d14581f8982721af").as_slice()
    );

    // FIPS-197 Appendix B AES-128 block encrypt + decrypt roundtrip
    let aes_key: [u8; 16] = hex_decode("2b7e151628aed2a6abf7158809cf4f3c")
        .try_into()
        .unwrap();
    let pt: [u8; 16] = hex_decode("3243f6a8885a308d313198a2e0370734")
        .try_into()
        .unwrap();
    let expected_ct: [u8; 16] = hex_decode("3925841d02dc09fbdc118597196a0b32")
        .try_into()
        .unwrap();
    let aes = Aes128::new(&aes_key);
    assert_eq!(aes.encrypt_block(&pt), expected_ct);
    assert_eq!(aes.decrypt_block(&expected_ct), pt);

    // RFC 3394 Section 4.1 AES-128 Key Wrap & Key Unwrap official vector
    let kek: [u8; 16] = hex_decode("000102030405060708090a0b0c0d0e0f")
        .try_into()
        .unwrap();
    let key_data = hex_decode("00112233445566778899aabbccddeeff");
    let expected_wrapped = hex_decode("1fa68b0a8112b447aef34bd8fb5a7b829d3e862371d2cfe5");
    let wrapped = aes_key_wrap(&kek, &key_data).unwrap();
    assert_eq!(wrapped, expected_wrapped);
    assert_eq!(aes_key_unwrap(&kek, &wrapped).unwrap(), key_data);
    let mut tampered = wrapped.clone();
    tampered[0] ^= 0x01;
    assert!(aes_key_unwrap(&kek, &tampered).is_err());

    // RFC 3610 Packet Vector #1 AES-128-CCM (M=8, L=2 -> IEEE 802.11i CCMP parameters)
    let ccm_key: [u8; 16] = hex_decode("c0c1c2c3c4c5c6c7c8c9cacbcccdcecf")
        .try_into()
        .unwrap();
    let nonce: [u8; 13] = hex_decode("00000003020100a0a1a2a3a4a5").try_into().unwrap();
    let aad = hex_decode("0001020304050607");
    let msg = hex_decode("08090a0b0c0d0e0f101112131415161718191a1b1c1d1e");
    let expected_ccm = hex_decode("588c979a61c663d2f066d0c2c0f989806d5f6b61dac38417e8d12cfdf926e0");
    let enc = ccmp_encrypt(&ccm_key, &nonce, &aad, &msg).unwrap();
    assert_eq!(enc, expected_ccm);
    assert_eq!(ccmp_decrypt(&ccm_key, &nonce, &aad, &enc).unwrap(), msg);
    let mut bad = enc.clone();
    bad[5] ^= 0x80;
    assert!(ccmp_decrypt(&ccm_key, &nonce, &aad, &bad).is_err());
}

#[test]
fn beacon_rsn_parsing_channel_mapping_and_llc_snap_bridge() {
    assert_eq!(channel_to_freq_mhz(6), Some(2437));
    assert_eq!(channel_to_freq_mhz(100), Some(5500));
    assert_eq!(freq_mhz_to_channel(5500), Some(100));
    assert!(is_dfs_channel(100));
    assert!(!is_dfs_channel(36));

    // WPA2-PSK CCMP on 5 GHz channel 100
    let rsn_wpa2 = RsnInfo::build_sta_wpa2_ie(CIPHER_CCMP_128);
    let b1 = build_test_beacon(
        [0x02, 0x11, 0x22, 0x33, 0x44, 0x55],
        "Lab5G",
        100,
        true,
        Some(&rsn_wpa2),
    );
    let info1 = parse_beacon_or_probe(&b1, 5500, -53, 1000).unwrap();
    assert_eq!(info1.ssid, "Lab5G");
    assert_eq!(info1.channel, 100);
    assert_eq!(info1.freq_mhz, 5500);
    assert_eq!(info1.security, SecurityKind::Wpa2PskCcmp);

    // WPA2/WPA3 transition RSN IE (both PSK and SAE AKMs advertised)
    let mut rsn_trans = vec![48, 24, 1, 0];
    rsn_trans.extend_from_slice(&CIPHER_CCMP_128);
    rsn_trans.extend_from_slice(&1u16.to_le_bytes());
    rsn_trans.extend_from_slice(&CIPHER_CCMP_128);
    rsn_trans.extend_from_slice(&2u16.to_le_bytes());
    rsn_trans.extend_from_slice(&AKM_PSK);
    rsn_trans.extend_from_slice(&AKM_SAE);
    rsn_trans.extend_from_slice(&0u16.to_le_bytes());
    let b2 = build_test_beacon(
        [0x02, 0x11, 0x22, 0x33, 0x44, 0x66],
        "Transition",
        36,
        true,
        Some(&rsn_trans),
    );
    let info2 = parse_beacon_or_probe(&b2, 5180, -60, 2000).unwrap();
    assert_eq!(info2.security, SecurityKind::Wpa2Wpa3Transition);
    assert!(info2.security.supports_wpa2_psk());

    // Open network
    let b3 = build_test_beacon(
        [0x02, 0x11, 0x22, 0x33, 0x44, 0x77],
        "GuestOpen",
        6,
        false,
        None,
    );
    let info3 = parse_beacon_or_probe(&b3, 2437, -70, 3000).unwrap();
    assert_eq!(info3.security, SecurityKind::Open);

    // STA advertises no 802.11w PMF and supports CCMP-128 group keys only; exclude TKIP-group & MFPR APs.
    let sta_rsn = RsnInfo::build_sta_wpa2_ie(CIPHER_CCMP_128);
    assert_eq!(sta_rsn[20] & 0xC0, 0);

    let mut tkip_rsn = sta_rsn.clone();
    tkip_rsn[4..8].copy_from_slice(&CIPHER_TKIP);
    assert!(
        !RsnInfo::parse(&tkip_rsn[2..])
            .unwrap()
            .security_kind()
            .supports_wpa2_psk()
    );

    let mut mfpr_rsn = sta_rsn.clone();
    mfpr_rsn[20] |= 0xC0;
    assert!(
        !RsnInfo::parse(&mfpr_rsn[2..])
            .unwrap()
            .security_kind()
            .supports_wpa2_psk()
    );

    // Ethernet II -> 802.11 STA->AP -> simulated AP QoS Data -> Ethernet II roundtrip
    let bssid = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x01];
    let sta_mac = [0x02, 0x00, 0x00, 0x00, 0x00, 0x42];
    let peer_mac = [0x02, 0x00, 0x00, 0x00, 0x00, 0x99];
    let mut eth_tx = Vec::new();
    eth_tx.extend_from_slice(&peer_mac);
    eth_tx.extend_from_slice(&sta_mac);
    eth_tx.extend_from_slice(&0x0800u16.to_be_bytes());
    eth_tx.extend_from_slice(b"ipv4-payload");
    let dot11_tx = encap_eth_to_80211_data(bssid, &eth_tx, 7, true).unwrap();
    assert_eq!(&dot11_tx[4..10], &bssid);
    assert_eq!(&dot11_tx[10..16], &sta_mac);
    assert_eq!(&dot11_tx[16..22], &peer_mac);
    assert_eq!(&dot11_tx[24..30], &LLC_SNAP_HDR);

    // Simulate QoS Data frame arriving AP -> STA
    let mut dot11_rx = Vec::new();
    let fc = FC_TYPE_DATA | FC_SUBTYPE_QOS_DATA | FC_FROM_DS;
    dot11_rx.extend_from_slice(&fc.to_le_bytes());
    dot11_rx.extend_from_slice(&0u16.to_le_bytes());
    dot11_rx.extend_from_slice(&sta_mac); // Addr1 = DA
    dot11_rx.extend_from_slice(&bssid); // Addr2 = BSSID
    dot11_rx.extend_from_slice(&peer_mac); // Addr3 = SA
    dot11_rx.extend_from_slice(&0u16.to_le_bytes());
    dot11_rx.extend_from_slice(&0u16.to_le_bytes()); // QoS Control
    dot11_rx.extend_from_slice(&LLC_SNAP_HDR);
    dot11_rx.extend_from_slice(&0x0800u16.to_be_bytes());
    dot11_rx.extend_from_slice(b"reply-payload");
    let eth_rx = decap_80211_data_to_eth(&dot11_rx).unwrap();
    assert_eq!(&eth_rx[0..6], &sta_mac);
    assert_eq!(&eth_rx[6..12], &peer_mac);
    assert_eq!(&eth_rx[12..14], &0x0800u16.to_be_bytes());
    assert_eq!(&eth_rx[14..], b"reply-payload");

    // Simulate 802.11ac/ax QoS A-MSDU containing two Ethernet subframes
    let mut amsdu = Vec::new();
    amsdu.extend_from_slice(&(FC_TYPE_DATA | FC_SUBTYPE_QOS_DATA | FC_FROM_DS).to_le_bytes());
    amsdu.extend_from_slice(&0u16.to_le_bytes());
    amsdu.extend_from_slice(&sta_mac);
    amsdu.extend_from_slice(&bssid);
    amsdu.extend_from_slice(&bssid);
    amsdu.extend_from_slice(&0u16.to_le_bytes());
    amsdu.extend_from_slice(&0x0080u16.to_le_bytes()); // QoS Control: A-MSDU present
    for (p, pad) in [(b"sub1".as_slice(), true), (b"sub22".as_slice(), false)] {
        let msdu_len = (8 + p.len()) as u16;
        amsdu.extend_from_slice(&sta_mac);
        amsdu.extend_from_slice(&peer_mac);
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
    let decoded_subs = decap_80211_data_to_eth_frames(&amsdu);
    assert_eq!(decoded_subs.len(), 2);
    assert_eq!(&decoded_subs[0][14..], b"sub1");
    assert_eq!(&decoded_subs[1][14..], b"sub22");
}

#[test]
fn wpa2_four_way_handshake_gtk_rotation_and_wrong_passphrase_fail_closed() {
    let aa = [0xAA, 0xBB, 0xCC, 0x11, 0x22, 0x33];
    let spa = [0x02, 0x00, 0x00, 0x12, 0x34, 0x56];
    let anonce = [0x11u8; 32];
    let snonce = [0x22u8; 32];
    let gtk1 = [0x5Au8; 16];
    let gtk2 = [0xA5u8; 16];
    let sta_rsn = RsnInfo::build_sta_wpa2_ie(CIPHER_CCMP_128);
    let pmk = pbkdf2_hmac_sha1_psk(b"CorrectPassphrase!", b"TestNet");
    let ap_ptk = derive_ptk(&pmk, aa, spa, &anonce, &snonce);

    let mut sta = FourWayHandshake::new(pmk, aa, spa, snonce, sta_rsn.clone(), sta_rsn.clone());
    assert!(!sta.is_authorized());

    // AP -> STA: M1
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

    let m2_raw = match sta.on_eapol_frame(&m1).unwrap() {
        HandshakeOutput::SendM2(raw) => raw,
        other => panic!("expected SendM2, got {other:?}"),
    };
    let m2 = EapolKeyFrame::parse(&m2_raw).unwrap();
    assert_eq!(m2.replay_counter, 1);
    assert_eq!(m2.nonce, snonce);
    assert_eq!(m2.key_data, sta_rsn);
    assert!(m2.verify_mic(&m2_raw, &ap_ptk.kck));
    assert!(!sta.is_authorized());

    // AP -> STA: M3 with AES-KW wrapped RSN IE + GTK KDE
    let mut m3_plain = sta_rsn.clone();
    m3_plain.extend_from_slice(&build_gtk_kde(1, &gtk1));
    let m3_wrapped = aes_key_wrap(&ap_ptk.kek, &pad_key_data_for_aes_kw(m3_plain)).unwrap();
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
        key_rsc: [0; 8],
        key_mic: [0; 16],
        key_data: m3_wrapped,
    }
    .serialize(Some(&ap_ptk.kck));

    match sta.on_eapol_frame(&m3).unwrap() {
        HandshakeOutput::Complete {
            m4_frame,
            ptk_tk,
            gtk,
        } => {
            let m4 = EapolKeyFrame::parse(&m4_frame).unwrap();
            assert_eq!(m4.replay_counter, 2);
            assert!(m4.verify_mic(&m4_frame, &ap_ptk.kck));
            assert_eq!(ptk_tk, ap_ptk.tk);
            let gtk = gtk.expect("GTK must be unwrapped");
            assert_eq!(gtk.key_id, 1);
            assert_eq!(gtk.key, gtk1);
        }
        other => panic!("expected Complete, got {other:?}"),
    }
    assert!(sta.is_authorized());

    // Replay regression must be rejected
    assert_eq!(
        sta.on_eapol_frame(&m1),
        Err(HandshakeError::ReplayCounterRegression)
    );

    // Group Key Rotation (GTK M1 -> M2)
    let g1_wrapped = aes_key_wrap(
        &ap_ptk.kek,
        &pad_key_data_for_aes_kw(build_gtk_kde(2, &gtk2)),
    )
    .unwrap();
    let g1 = EapolKeyFrame {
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
        key_rsc: [0; 8],
        key_mic: [0; 16],
        key_data: g1_wrapped,
    }
    .serialize(Some(&ap_ptk.kck));
    match sta.on_eapol_frame(&g1).unwrap() {
        HandshakeOutput::GroupKeyRotated { m2_frame, gtk } => {
            let gm2 = EapolKeyFrame::parse(&m2_frame).unwrap();
            assert_eq!(gm2.replay_counter, 3);
            assert!(gm2.verify_mic(&m2_frame, &ap_ptk.kck));
            assert_eq!(gtk.key_id, 2);
            assert_eq!(gtk.key, gtk2);
        }
        other => panic!("expected GroupKeyRotated, got {other:?}"),
    }

    // Wrong passphrase must fail closed on M3 MIC verification and never authorize.
    let bad_pmk = pbkdf2_hmac_sha1_psk(b"WrongPassphrase!", b"TestNet");
    let mut bad_sta =
        FourWayHandshake::new(bad_pmk, aa, spa, snonce, sta_rsn.clone(), sta_rsn.clone());
    assert!(matches!(
        bad_sta.on_eapol_frame(&m1),
        Ok(HandshakeOutput::SendM2(_))
    ));
    assert_eq!(bad_sta.on_eapol_frame(&m3), Err(HandshakeError::InvalidMic));
    assert!(!bad_sta.is_authorized());

    // Downgrade / tampered RSN IE inside M3 must fail closed with RsnIeMismatch.
    let mut wrong_ap_rsn = sta_rsn.clone();
    wrong_ap_rsn[5] ^= 0x01;
    let mut rsn_sta = FourWayHandshake::new(pmk, aa, spa, snonce, sta_rsn, wrong_ap_rsn);
    assert!(matches!(
        rsn_sta.on_eapol_frame(&m1),
        Ok(HandshakeOutput::SendM2(_))
    ));
    assert_eq!(
        rsn_sta.on_eapol_frame(&m3),
        Err(HandshakeError::RsnIeMismatch)
    );
    assert!(!rsn_sta.is_authorized());
}

fn build_mgmt_resp(subtype: u16, bssid: [u8; 6], sta_mac: [u8; 6], body: &[u8]) -> Vec<u8> {
    let mut f = Vec::with_capacity(24 + body.len());
    f.extend_from_slice(&(FC_TYPE_MGMT | subtype).to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&sta_mac);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&bssid);
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(body);
    f
}

#[test]
fn mlme_full_connect_deauth_backoff_reconnect_and_rejection_flows() {
    let bssid = [0xAA, 0xBB, 0xCC, 0x01, 0x02, 0x03];
    let sta_mac = [0x02, 0x00, 0x00, 0x00, 0x00, 0x10];
    let rsn = RsnInfo::build_sta_wpa2_ie(CIPHER_CCMP_128);
    let beacon = build_test_beacon(bssid, "CranLab", 100, true, Some(&rsn));
    let profile = WifiProfile::from_passphrase("CranLab", "TestPassphrase123", true).unwrap();
    let pmk = *profile.credentials.psk().unwrap();
    let anonce = [0x33u8; 32];
    let snonce = [0x44u8; 32];
    let gtk = [0x77u8; 16];
    let ap_ptk = derive_ptk(&pmk, bssid, sta_mac, &anonce, &snonce);

    let mut mlme = WifiMlme::new(sta_mac);
    let mut t = 1_000_000_000u64;

    // 1. Connect triggers scan because BSS is not yet cached.
    let acts = mlme.connect(profile.clone(), snonce, t);
    assert_eq!(mlme.state(), MlmeState::Scanning);
    assert!(matches!(acts.as_slice(), [MlmeAction::StartScan { .. }]));

    // 2. Beacon arrives on 5 GHz ch 100 -> scan complete -> tunes & sends Auth req.
    assert!(mlme.on_beacon_or_probe(&beacon, 5500, -50, t));
    let acts = mlme.on_scan_complete(t);
    assert_eq!(mlme.state(), MlmeState::Authenticating);
    assert!(matches!(
        acts[0],
        MlmeAction::TuneChannel {
            channel: 100,
            freq_mhz: 5500
        }
    ));
    assert!(matches!(acts[1], MlmeAction::SendMgmt(_)));

    // 3. Auth failure addressed to a different STA on the same BSSID must be ignored.
    let other_sta = [0x02, 0x00, 0x00, 0x00, 0x00, 0x99];
    let other_fail = build_mgmt_resp(FC_SUBTYPE_AUTH, bssid, other_sta, &[0, 0, 2, 0, 1, 0]);
    assert!(mlme.on_mgmt_frame(&other_fail, t).is_empty());
    assert_eq!(mlme.state(), MlmeState::Authenticating);

    // Real Auth failure status=1 addressed to our STA enters backoff without opening data port.
    let auth_fail = build_mgmt_resp(FC_SUBTYPE_AUTH, bssid, sta_mac, &[0, 0, 2, 0, 1, 0]);
    let _ = mlme.on_mgmt_frame(&auth_fail, t);
    assert_eq!(mlme.state(), MlmeState::Backoff);
    assert!(!mlme.is_data_port_open());

    // 4. Advance past backoff -> rescans; a stalled scan times out back to Backoff,
    //    then the next rescan completes and connects through Auth, Assoc, 4-Way Handshake.
    t += INITIAL_BACKOFF_NS;
    let acts = mlme.tick(t, Some(snonce));
    assert_eq!(mlme.state(), MlmeState::Scanning);
    assert!(matches!(acts.as_slice(), [MlmeAction::StartScan { .. }]));
    t += SCAN_TIMEOUT_NS;
    let _ = mlme.tick(t, None);
    assert_eq!(mlme.state(), MlmeState::Backoff);
    t += MAX_BACKOFF_NS;
    let acts = mlme.tick(t, Some(snonce));
    assert_eq!(mlme.state(), MlmeState::Scanning);
    assert!(matches!(acts.as_slice(), [MlmeAction::StartScan { .. }]));
    // Fresh beacon from rescan is required after backoff clears stale scan entries.
    assert!(mlme.on_beacon_or_probe(&beacon, 5500, -50, t));
    let _ = mlme.on_scan_complete(t);
    assert_eq!(mlme.state(), MlmeState::Authenticating);

    // Scan refresh during active join must not retune or wipe state.
    assert!(mlme.start_scan(t + 100).is_empty());
    assert_eq!(mlme.state(), MlmeState::Authenticating);

    let auth_ok = build_mgmt_resp(FC_SUBTYPE_AUTH, bssid, sta_mac, &[0, 0, 2, 0, 0, 0]);
    let acts = mlme.on_mgmt_frame(&auth_ok, t);
    assert_eq!(mlme.state(), MlmeState::Associating);
    assert!(matches!(acts.as_slice(), [MlmeAction::SendMgmt(_)]));

    // Assoc Resp: cap(2) + status(2)=0 + aid(2)=0xC005 (AID=5)
    let assoc_ok = build_mgmt_resp(
        FC_SUBTYPE_ASSOC_RESP,
        bssid,
        sta_mac,
        &[0x01, 0x04, 0x00, 0x00, 0x05, 0xC0],
    );
    let acts = mlme.on_mgmt_frame(&assoc_ok, t);
    assert_eq!(mlme.state(), MlmeState::FourWayHandshake);
    assert!(!mlme.is_data_port_open());
    assert!(matches!(
        acts.as_slice(),
        [MlmeAction::ConfigureBss { aid: 5, .. }]
    ));

    // Complete 4-way handshake M1 -> M2 -> M3 -> M4
    let m1 = EapolKeyFrame {
        version: 2,
        desc_type: EAPOL_DESC_TYPE_RSN,
        key_info: KEY_INFO_VERSION_HMAC_SHA1_AES | KEY_INFO_PAIRWISE | KEY_INFO_ACK,
        key_len: 16,
        replay_counter: 10,
        nonce: anonce,
        key_iv: [0; 16],
        key_rsc: [0; 8],
        key_mic: [0; 16],
        key_data: Vec::new(),
    }
    .serialize(None);
    let acts = mlme.on_eapol_frame(bssid, &m1, t);
    assert!(matches!(acts.as_slice(), [MlmeAction::SendEapol { .. }]));
    assert!(!mlme.is_data_port_open());

    let mut m3_plain = rsn.clone();
    m3_plain.extend_from_slice(&build_gtk_kde(1, &gtk));
    let m3_wrapped = aes_key_wrap(&ap_ptk.kek, &pad_key_data_for_aes_kw(m3_plain)).unwrap();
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
        replay_counter: 11,
        nonce: anonce,
        key_iv: [0; 16],
        key_rsc: [0; 8],
        key_mic: [0; 16],
        key_data: m3_wrapped,
    }
    .serialize(Some(&ap_ptk.kck));
    let acts = mlme.on_eapol_frame(bssid, &m3, t);
    // Data port must stay closed until prerequisite hardware key actions complete.
    assert!(!mlme.is_data_port_open());
    assert!(
        acts.iter()
            .any(|a| matches!(a, MlmeAction::InstallPairwiseKey { tk, .. } if *tk == ap_ptk.tk))
    );
    assert!(
        acts.iter().any(
            |a| matches!(a, MlmeAction::InstallGroupKey { key_id: 1, gtk: g, .. } if *g == gtk)
        )
    );
    assert!(
        acts.iter()
            .any(|a| matches!(a, MlmeAction::SetDataPortOpen(true)))
    );
    mlme.confirm_data_port_open();
    assert_eq!(mlme.state(), MlmeState::Connected);
    assert!(mlme.is_data_port_open());

    // Zero secret leakage (both hex and decimal byte formatting) in successful install actions!
    let install_acts_dbg = format!("{acts:?}");
    assert!(!install_acts_dbg.contains(&format!("{:?}", ap_ptk.tk)));
    assert!(!install_acts_dbg.contains(&format!("{gtk:?}")));
    assert!(!install_acts_dbg.contains(&hex_encode(&ap_ptk.tk)));
    assert!(!install_acts_dbg.contains(&hex_encode(&gtk)));

    // 4b. Lost M4 -> AP retransmits M3 with higher replay counter: acknowledge with M4 only,
    //     without reinstalling PTK/GTK (KRACK-safe) while keeping data port open.
    let mut m3_retry = EapolKeyFrame::parse(&m3).unwrap();
    m3_retry.replay_counter += 1;
    let retry_acts = mlme.on_eapol_frame(bssid, &m3_retry.serialize(Some(&ap_ptk.kck)), t + 1);
    assert!(matches!(
        retry_acts.as_slice(),
        [MlmeAction::SendEapol { .. }]
    ));
    assert!(mlme.is_data_port_open());

    // 5. Deauth while connected immediately closes data port, clears keys, and enters backoff.
    let deauth = build_mgmt_resp(FC_SUBTYPE_DEAUTH, bssid, sta_mac, &[0x07, 0x00]);
    let acts = mlme.on_mgmt_frame(&deauth, t);
    assert_eq!(mlme.state(), MlmeState::Backoff);
    assert!(!mlme.is_data_port_open());
    assert!(acts.contains(&MlmeAction::SetDataPortOpen(false)));
    assert!(acts.contains(&MlmeAction::ClearKeys));

    // Zero secret leakage in Debug formatting of MLME actions or status.
    let psk_hex = hex_encode(&pmk);
    let tk_hex = hex_encode(&ap_ptk.tk);
    let gtk_hex = hex_encode(&gtk);
    let status_dbg = format!("{:?}", mlme.status());
    let acts_dbg = format!("{acts:?}");
    for secret in [
        "TestPassphrase123",
        psk_hex.as_str(),
        tk_hex.as_str(),
        gtk_hex.as_str(),
    ] {
        assert!(
            !status_dbg.contains(secret),
            "secret leaked in status Debug"
        );
        assert!(!acts_dbg.contains(secret), "secret leaked in actions Debug");
    }
}

#[test]
fn profile_store_roundtrip_corruption_rejection_and_zero_secret_redaction() {
    let secret_pass = "UltraSecretPassphrase#2026";
    let wpa2 = WifiProfile::from_passphrase("HomeLab5G", secret_pass, true).unwrap();
    let psk_hex = hex_encode(wpa2.credentials.psk().unwrap());
    let open = WifiProfile::open("CafeGuest", false).unwrap();

    let mut store = WifiProfileStore::new();
    store.upsert(wpa2.clone()).unwrap();
    store.upsert(open.clone()).unwrap();

    // Persistence roundtrip
    let encoded = store.encode().unwrap();
    // Raw plaintext passphrase must NEVER appear in the encoded store!
    assert!(
        !encoded
            .windows(secret_pass.len())
            .any(|w| w == secret_pass.as_bytes()),
        "raw passphrase must never be persisted"
    );
    let decoded = WifiProfileStore::decode(&encoded).unwrap();
    assert_eq!(decoded, store);

    // Corruption rejection
    let mut bad = encoded.clone();
    bad[10] ^= 0xFF;
    assert!(WifiProfileStore::decode(&bad).is_err());

    // Strict zero-secret redaction across Debug, summary, and JSON outputs
    let surfaces = [
        format!("{wpa2:?}"),
        format!("{store:?}"),
        wpa2.redacted_summary(),
        store.redacted_json(),
    ];
    for text in &surfaces {
        assert!(!text.contains(secret_pass), "passphrase leaked in: {text}");
        assert!(!text.contains(&psk_hex), "full PSK leaked in: {text}");
        assert!(
            !text.contains(&psk_hex[..16]),
            "PSK prefix leaked in: {text}"
        );
    }
    assert!(store.redacted_json().contains("\"ssid\":\"HomeLab5G\""));
    assert!(store.redacted_json().contains("\"security\":\"wpa2-psk\""));
}

#[test]
fn mlme_rescan_eviction_roaming_and_rekey_timeout_and_debug_redaction() {
    let old_ap = [0x02, 0x00, 0x00, 0x00, 0x00, 0x01];
    let new_ap = [0x02, 0x00, 0x00, 0x00, 0x00, 0x02];
    let sta_mac = [0x02, 0x00, 0x00, 0x00, 0x00, 0x03];
    let rsn = RsnInfo::build_sta_wpa2_ie(CIPHER_CCMP_128);
    let b_old = build_test_beacon(old_ap, "LabNet", 1, false, None);
    let b_new = build_test_beacon(new_ap, "LabNet", 6, false, None);

    // 1. Empty rescan after backoff must NOT reuse vanished strong AP.
    let mut m = WifiMlme::new(sta_mac);
    let _ = m.connect(WifiProfile::open("LabNet", true).unwrap(), [1; 32], 0);
    assert!(m.on_beacon_or_probe(&b_old, 2412, -20, 0));
    let _ = m.on_scan_complete(0);
    assert_eq!(m.state(), MlmeState::Authenticating);
    // Coalesce/refuse scan during active join.
    assert!(m.start_scan(100).is_empty());
    assert_eq!(m.state(), MlmeState::Authenticating);

    let _ = m.tick(AUTH_TIMEOUT_NS, None);
    assert_eq!(m.state(), MlmeState::Backoff);
    let _ = m.tick(AUTH_TIMEOUT_NS + INITIAL_BACKOFF_NS, None);
    assert_eq!(m.state(), MlmeState::Scanning);
    // Duplicate start_scan while already Scanning must coalesce.
    assert!(
        m.start_scan(AUTH_TIMEOUT_NS + INITIAL_BACKOFF_NS + 1)
            .is_empty()
    );
    let _ = m.on_scan_complete(5_000_000_000);
    assert_eq!(m.state(), MlmeState::Backoff);

    // 2. After moving to a new AP (even with weaker RSSI than vanished old_ap), new_ap wins.
    let t_retry2 = 5_000_000_000 + MAX_BACKOFF_NS;
    let _ = m.tick(t_retry2, None);
    assert_eq!(m.state(), MlmeState::Scanning);
    assert!(m.on_beacon_or_probe(&b_new, 2437, -55, t_retry2));
    let _ = m.on_scan_complete(t_retry2);
    assert_eq!(m.state(), MlmeState::Authenticating);
    assert_eq!(m.status().bssid, Some(new_ap));

    // 3. Connected PTK rekey keeps installed keys isolated until M3 and recovers via bounded timeout.
    let profile = WifiProfile::from_passphrase("SecLab", "PassphraseRekey#1", true).unwrap();
    let pmk = *profile.credentials.psk().unwrap();
    let anonce1 = [0x33u8; 32];
    let snonce1 = [0x44u8; 32];
    let gtk1 = [0x55u8; 16];
    let ptk1 = derive_ptk(&pmk, old_ap, sta_mac, &anonce1, &snonce1);
    let mut w = WifiMlme::new(sta_mac);
    let mut t = 1_000_000_000u64;
    let _ = w.connect(profile, snonce1, t);
    assert!(w.on_beacon_or_probe(
        &build_test_beacon(old_ap, "SecLab", 100, true, Some(&rsn)),
        5500,
        -45,
        t
    ));
    let _ = w.on_scan_complete(t);
    let _ = w.on_mgmt_frame(
        &build_mgmt_resp(FC_SUBTYPE_AUTH, old_ap, sta_mac, &[0, 0, 2, 0, 0, 0]),
        t,
    );
    let _ = w.on_mgmt_frame(
        &build_mgmt_resp(
            FC_SUBTYPE_ASSOC_RESP,
            old_ap,
            sta_mac,
            &[0x01, 0x04, 0x00, 0x00, 0x02, 0xC0],
        ),
        t,
    );
    let m1 = EapolKeyFrame {
        version: 2,
        desc_type: EAPOL_DESC_TYPE_RSN,
        key_info: KEY_INFO_VERSION_HMAC_SHA1_AES | KEY_INFO_PAIRWISE | KEY_INFO_ACK,
        key_len: 16,
        replay_counter: 1,
        nonce: anonce1,
        key_iv: [0; 16],
        key_rsc: [0; 8],
        key_mic: [0; 16],
        key_data: Vec::new(),
    };
    let _ = w.on_eapol_frame(old_ap, &m1.serialize(None), t);
    let mut m3_plain = rsn.clone();
    m3_plain.extend_from_slice(&build_gtk_kde(1, &gtk1));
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
        nonce: anonce1,
        key_iv: [0; 16],
        key_rsc: [0; 8],
        key_mic: [0; 16],
        key_data: aes_key_wrap(&ptk1.kek, &pad_key_data_for_aes_kw(m3_plain)).unwrap(),
    };
    let _ = w.on_eapol_frame(old_ap, &m3.serialize(Some(&ptk1.kck)), t);
    assert!(!w.is_data_port_open());
    w.confirm_data_port_open();
    assert_eq!(w.state(), MlmeState::Connected);
    assert!(w.is_data_port_open());

    // AP initiates PTK rekey M1, then stalls (no M3 arrives).
    let mut rekey_m1 = m1.clone();
    rekey_m1.replay_counter = 4;
    rekey_m1.nonce = [0x57; 32];
    let rekey_acts = w.on_eapol_frame(old_ap, &rekey_m1.serialize(None), t + 1);
    assert!(matches!(
        rekey_acts.as_slice(),
        [MlmeAction::SendEapol { .. }]
    ));
    assert!(w.is_data_port_open());
    // While rekey is pending, an old M3 retry authenticated with installed ptk1 still validates.
    let mut m3_late = m3.clone();
    m3_late.replay_counter = 5;
    let m3_late_acts = w.on_eapol_frame(old_ap, &m3_late.serialize(Some(&ptk1.kck)), t + 2);
    assert!(matches!(
        m3_late_acts.as_slice(),
        [MlmeAction::SendEapol { .. }]
    ));
    // Once rekey deadline elapses, Connected tick tears down cleanly into Backoff.
    t += HANDSHAKE_TIMEOUT_NS + 10;
    let timeout_acts = w.tick(t, None);
    assert_eq!(w.state(), MlmeState::Backoff);
    assert!(!w.is_data_port_open());
    assert!(timeout_acts.contains(&MlmeAction::ClearKeys));
    assert!(timeout_acts.contains(&MlmeAction::SetDataPortOpen(false)));

    // 4. Redacted Debug on HandshakeOutput and EapolKeyFrame never leaks raw bytes or decimal arrays.
    let dummy = [91u8; 16];
    let out = HandshakeOutput::Complete {
        m4_frame: vec![42; 99],
        ptk_tk: dummy,
        gtk: None,
    };
    let out_dbg = format!("{out:?}");
    assert!(!out_dbg.contains(&format!("{dummy:?}")));
    assert!(!out_dbg.contains("91, 91"));
    assert!(!out_dbg.contains("42, 42"));
    let frame_dbg = format!("{m3:?}");
    assert!(!frame_dbg.contains(&format!("{anonce1:?}")));
    assert!(!frame_dbg.contains("51, 51"));

    // 5. Background scan while Connected recovers after timeout without dropping data link.
    let mut bg = WifiMlme::new(sta_mac);
    let _ = bg.connect(WifiProfile::open("LabNet", true).unwrap(), [1; 32], 0);
    assert!(bg.on_beacon_or_probe(&b_old, 2412, -25, 0));
    let _ = bg.on_scan_complete(0);
    let _ = bg.on_mgmt_frame(
        &build_mgmt_resp(FC_SUBTYPE_AUTH, old_ap, sta_mac, &[0, 0, 2, 0, 0, 0]),
        1,
    );
    let _ = bg.on_mgmt_frame(
        &build_mgmt_resp(
            FC_SUBTYPE_ASSOC_RESP,
            old_ap,
            sta_mac,
            &[0x01, 0x00, 0x00, 0x00, 0x05, 0xC0],
        ),
        2,
    );
    assert!(!bg.is_data_port_open());
    bg.confirm_data_port_open();
    assert!(bg.is_data_port_open());
    assert!(matches!(
        bg.start_scan(3).as_slice(),
        [MlmeAction::StartScan { .. }]
    ));
    // Overlapping scan while background scan is pending coalesces.
    assert!(bg.start_scan(4).is_empty());
    // Lost scan completion expires cleanly without disturbing Connected data port.
    let _ = bg.tick(SCAN_TIMEOUT_NS + 5, None);
    assert!(bg.is_data_port_open());
    assert_eq!(bg.state(), MlmeState::Connected);
    assert!(matches!(
        bg.start_scan(SCAN_TIMEOUT_NS + 6).as_slice(),
        [MlmeAction::StartScan { .. }]
    ));

    // 6. Calling connect() during an already-running full scan coalesces without duplicate StartScan.
    let mut coal = WifiMlme::new(sta_mac);
    assert!(matches!(
        coal.start_scan(1).as_slice(),
        [MlmeAction::StartScan { .. }]
    ));
    let reqs = coal.connect(WifiProfile::open("LabNet", true).unwrap(), [1; 32], 2);
    assert!(
        reqs.iter()
            .all(|a| !matches!(a, MlmeAction::StartScan { .. }))
    );
    assert_eq!(coal.state(), MlmeState::Scanning);
    assert!(coal.on_beacon_or_probe(&b_old, 2412, -20, 3));
    let _ = coal.on_scan_complete(4);
    assert_eq!(coal.state(), MlmeState::Authenticating);
}

#[test]
fn synthetic_store_canonical_backup_corrupt_restore_forget_and_access_gates() {
    use cranos_runtime::wifi::storage::{
        WIFI_STORE_PATH, WifiStoreIo, backup_file_name, is_restricted_secret_path,
        is_restricted_secret_write_path, restore_profiles_from, stage_forget, stage_upsert,
        wifi_backup_path,
    };
    use std::collections::BTreeMap;

    struct SyntheticFat32Io {
        files: BTreeMap<String, Vec<u8>>,
        fail_writes: bool,
        fail_backup_only: bool,
    }

    impl SyntheticFat32Io {
        fn new() -> Self {
            Self {
                files: BTreeMap::new(),
                fail_writes: false,
                fail_backup_only: false,
            }
        }
    }

    impl WifiStoreIo for SyntheticFat32Io {
        fn read_complete(&self, path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
            let bytes = self
                .files
                .get(path)
                .ok_or_else(|| String::from("not found"))?;
            if bytes.len() > max_bytes {
                return Err(String::from("exceeds limit"));
            }
            Ok(bytes.clone())
        }

        fn write_safe(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
            if self.fail_writes || (self.fail_backup_only && path == wifi_backup_path()) {
                return Err(String::from("simulated ESP write failure"));
            }
            // Mirrors fat32::write_file_safe canonical <STEM>.BAK backup creation.
            if let Some(old) = self.files.get(path).cloned() {
                let (dir, name) = path.rsplit_once('/').unwrap_or(("", path));
                let bak_name = backup_file_name(name);
                if !bak_name.eq_ignore_ascii_case(name) {
                    let bak_path = if dir.is_empty() {
                        bak_name
                    } else {
                        format!("{dir}/{bak_name}")
                    };
                    self.files.insert(bak_path, old);
                }
            }
            self.files.insert(String::from(path), data.to_vec());
            Ok(())
        }
    }

    // 1. Canonical backup name matches fat32 <STEM>.BAK rule.
    //    - Real credential files are restricted on ALL surfaces (reads, listings, writes).
    //    - Implicit backup-colliding names are restricted ONLY for writes in /esp/EFI/cranos.
    //    - Unrelated paths like /esp/docs/WIFI.TXT are never hidden or blocked.
    assert_eq!(backup_file_name("WIFI.KEY"), "WIFI.BAK");
    assert_eq!(wifi_backup_path(), "/esp/EFI/cranos/WIFI.BAK");
    for blocked_all in [
        "/esp/EFI/cranos/WIFI.KEY",
        "/esp/EFI/cranos/WIFI.BAK",
        "/EFI/cranos/wifi.bak",
        "/esp/EFI/cranos/WIFI.KEY/",
        "/esp/EFI/cranos/WIFI.KEY.BAK",
        "/esp/EFI/cranos/WIFI.DAT",
        "/esp/docs/WIFI.KEY",
        "/esp/docs/WIFI.BAK",
        "WIFI.BAK",
        "/esp/EFI/cranos/OPENED.KEY",
        "esp0:/efi/cranos/opened.bak",
        "/esp/EFI/cranos/OPENLIST.DAT",
        "/EFI/cranos/openlist.bak",
        "/esp/EFI/cranos/token",
        "/esp0/EFI/CRANOS/TOKEN",
        "esp0:/EFI/cranos/token",
        "/EFI/cranos/token/",
        "EFI/cranos/token.",
        "/EFI/cranos/TOKEN.BAK",
        "/EFI/cranos/sub/../token",
        "/vfat1/EFI/cranos/token",
        "/esp/EFI/cranos/LOCK.KEY",
        "/EFI/cranos/lock.bak",
        "/esp0/EFI/cranos/LOCKTRY.DAT",
        "/esp/EFI/cranos/locktry.bak.",
        "/esp/EFI/cranos/STORE.KEY",
        "/vfat0/efi/cranos/store.bak",
    ] {
        assert!(
            is_restricted_secret_path(blocked_all),
            "expected restricted path: {blocked_all}"
        );
        assert!(
            is_restricted_secret_write_path(blocked_all),
            "expected restricted write path: {blocked_all}"
        );
    }
    for blocked_write_only in [
        "/esp/EFI/cranos/WIFI.TXT",
        "/EFI/cranos/wifi",
        "/esp0/efi/CRANOS/w!i!f!i.cfg",
        "esp0:/EFI/cranos/WIFI.TXT",
        "/esp/EFI/cranos/sub/../WIFI.TXT",
        "/esp/EFI/./cranos//WIFI.TXT/",
        "/esp/EFI/cranos/lock.txt",
        "/esp/EFI/cranos/LOCKTRY",
        "/esp/EFI/cranos/store.cfg",
    ] {
        assert!(
            !is_restricted_secret_path(blocked_write_only),
            "read/list should not treat non-credential file as secret: {blocked_write_only}"
        );
        assert!(
            is_restricted_secret_write_path(blocked_write_only),
            "expected write block for implicit backup collision: {blocked_write_only}"
        );
    }
    for allowed in [
        "/esp/EFI/cranos/NET.CFG",
        "/esp/EFI/cranos/SYSTEM.CFG",
        "/esp/EFI/cranos/CRANVR.ID",
        "/esp/EFI/cranos/WIFI2.CFG",
        "/esp/docs/WIFI.TXT",
        "/esp/WIFI.TXT",
        "/esp/EFI/cranos/sub/WIFI.TXT",
        "token",
        "/vol0/home/s/project/token",
        "/esp/cranos/token",
        "/esp/EFI/cranos/sub/token",
        "/esp/EFI/cranos/tokens",
        "/vol0/docs/opened.txt",
        "/esp/docs/OPENED.KEY",
        "/vol0/home/s/project/lock.key",
        "/esp/docs/LOCK.TXT",
        "/esp/EFI/cranos/STORAGE.CPO",
        "/esp/docs/STORE.KEY",
    ] {
        assert!(
            !is_restricted_secret_path(allowed),
            "unexpectedly blocked legitimate path: {allowed}"
        );
        assert!(
            !is_restricted_secret_write_path(allowed),
            "unexpectedly blocked legitimate write path: {allowed}"
        );
    }

    let mut io = SyntheticFat32Io::new();
    let mut store = WifiProfileStore::new();
    let p_a = WifiProfile::from_passphrase("NetA", "SYNTHETIC-SECRET-AAAA", true).unwrap();
    let p_b = WifiProfile::from_passphrase("NetB", "SYNTHETIC-SECRET-BBBB", false).unwrap();

    // 2. Save NetA, then overwrite with NetA + NetB -> WIFI.BAK holds NetA.
    stage_upsert(&mut store, &mut io, p_a.clone()).unwrap();
    stage_upsert(&mut store, &mut io, p_b.clone()).unwrap();
    assert!(io.files.contains_key(WIFI_STORE_PATH));
    assert!(io.files.contains_key(&wifi_backup_path()));

    // 3. Corrupt primary WIFI.KEY -> restore falls back to canonical WIFI.BAK and recovers NetA.
    io.files.get_mut(WIFI_STORE_PATH).unwrap()[8] ^= 0xFF;
    let (restored, note) = restore_profiles_from(&io);
    assert!(note.is_some(), "expected fallback diagnostic note");
    assert!(restored.find("NetA").is_some());
    assert!(restored.find("NetB").is_none());

    // 4. Failed persistence leaves staged in-memory store untouched.
    let mut staged = restored.clone();
    io.fail_writes = true;
    assert!(stage_upsert(&mut staged, &mut io, p_b.clone()).is_err());
    assert!(staged.find("NetB").is_none());
    assert!(stage_forget(&mut staged, &mut io, "NetA").is_err());
    assert!(staged.find("NetA").is_some());
    io.fail_writes = false;

    // 5. Save NetA + NetB, then Forget NetB, then corrupt primary WIFI.KEY -> NetB MUST NOT resurrect!
    stage_upsert(&mut staged, &mut io, p_b.clone()).unwrap();
    assert!(stage_forget(&mut staged, &mut io, "NetB").unwrap());
    assert!(staged.find("NetB").is_none());
    io.files.get_mut(WIFI_STORE_PATH).unwrap()[8] ^= 0xAA;
    let (after_forget_b, _) = restore_profiles_from(&io);
    assert!(after_forget_b.find("NetA").is_some());
    assert!(
        after_forget_b.find("NetB").is_none(),
        "forgotten profile resurrected from backup!"
    );

    // 6. Backup-only failure during stage_forget: primary succeeds, RAM matches committed primary,
    //    partial failure is reported, and retry succeeds idempotently even after simulated restart.
    let mut staged2 = after_forget_b;
    stage_upsert(&mut staged2, &mut io, p_b.clone()).unwrap();
    io.fail_backup_only = true;
    let partial_err = stage_forget(&mut staged2, &mut io, "NetB").unwrap_err();
    assert!(
        partial_err.contains("backup scrub"),
        "expected partial backup scrub error, got: {partial_err}"
    );
    assert!(
        staged2.find("NetB").is_none(),
        "in-memory store must reflect committed primary after primary write succeeded"
    );
    let (mut restarted, _) = restore_profiles_from(&io);
    assert_eq!(
        staged2.find("NetB").is_some(),
        restarted.find("NetB").is_some(),
        "RAM and restarted primary state must match"
    );
    // Retrying while backup writes still fail must still report Err rather than silent Ok(false).
    assert!(stage_forget(&mut restarted, &mut io, "NetB").is_err());
    // Re-enable backup writes: retry after restart scrubs WIFI.BAK, then becomes idempotent no-op.
    io.fail_backup_only = false;
    assert!(stage_forget(&mut restarted, &mut io, "NetB").unwrap());
    assert!(!stage_forget(&mut restarted, &mut io, "NetB").unwrap());
    // Corrupt primary WIFI.KEY -> restored fallback MUST contain only NetA (never resurrect NetB).
    io.files.get_mut(WIFI_STORE_PATH).unwrap()[8] ^= 0x33;
    let (after_retry_corrupt, _) = restore_profiles_from(&io);
    assert!(after_retry_corrupt.find("NetA").is_some());
    assert!(
        after_retry_corrupt.find("NetB").is_none(),
        "forgotten profile resurrected after backup scrub retry!"
    );

    // 7. Forget last profile NetA, corrupt primary WIFI.KEY -> restored store MUST stay empty!
    let mut staged3 = after_retry_corrupt;
    assert!(stage_forget(&mut staged3, &mut io, "NetA").unwrap());
    io.files.get_mut(WIFI_STORE_PATH).unwrap()[8] ^= 0x55;
    let (after_forget_all, _) = restore_profiles_from(&io);
    assert!(
        after_forget_all.profiles().is_empty(),
        "forgotten last profile resurrected from backup!"
    );
}

#[test]
fn controller_failed_key_install_aborts_fail_closed_and_enforces_wpa2_tx_rx() {
    use cranos_runtime::wifi::controller::{WifiController, WifiHardware, WifiRxEvent};

    struct FakeWifiHw {
        mac: [u8; 6],
        fail_ptk: bool,
        fail_gtk: bool,
        active_bss: bool,
        ptk_installed: bool,
        gtk_installed: bool,
        installed_gtk_rsc: Option<[u8; 6]>,
        clear_keys_calls: usize,
        teardown_calls: usize,
        tx_eth_frames: Vec<(Vec<u8>, bool)>,
        rx_events: Vec<WifiRxEvent>,
    }

    impl FakeWifiHw {
        fn new(mac: [u8; 6]) -> Self {
            Self {
                mac,
                fail_ptk: false,
                fail_gtk: false,
                active_bss: false,
                ptk_installed: false,
                gtk_installed: false,
                installed_gtk_rsc: None,
                clear_keys_calls: 0,
                teardown_calls: 0,
                tx_eth_frames: Vec::new(),
                rx_events: Vec::new(),
            }
        }
    }

    impl WifiHardware for FakeWifiHw {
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
            _link: cranos_runtime::wifi::frame::AssocLinkConfig,
        ) -> Result<(), String> {
            Ok(())
        }
        fn send_mgmt(&mut self, _frame: &[u8]) -> Result<(), String> {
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
            if self.fail_ptk {
                return Err(String::from("simulated PTK firmware rejection"));
            }
            self.ptk_installed = true;
            Ok(())
        }
        fn install_group_key(
            &mut self,
            _key_id: u8,
            _gtk: [u8; 16],
            rsc: [u8; 6],
        ) -> Result<(), String> {
            if self.fail_gtk {
                return Err(String::from("simulated GTK firmware rejection"));
            }
            self.gtk_installed = true;
            self.installed_gtk_rsc = Some(rsc);
            Ok(())
        }
        fn clear_keys(&mut self) {
            self.clear_keys_calls += 1;
            self.ptk_installed = false;
            self.gtk_installed = false;
        }
        fn teardown_bss(&mut self) {
            self.teardown_calls += 1;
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

    let bssid = [0xAA, 0xBB, 0xCC, 0x44, 0x55, 0x66];
    let sta_mac = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
    let anonce = [0x12u8; 32];
    let snonce = [0x34u8; 32];
    let gtk = [0x77u8; 16];
    let expected_rsc = [0x2A, 0x01, 0x00, 0x00, 0x00, 0x00];
    let rsn = RsnInfo::build_sta_wpa2_ie(CIPHER_CCMP_128);
    let profile =
        WifiProfile::from_passphrase("FailCloseLab", "SYNTHETIC-TEST-SECRET-9999", false).unwrap();
    let pmk = *profile.credentials.psk().unwrap();
    let ap_ptk = derive_ptk(&pmk, bssid, sta_mac, &anonce, &snonce);

    let drive_to_m3 = |ctrl: &mut WifiController<FakeWifiHw>| {
        ctrl.connect(profile.clone(), snonce, 100);
        ctrl.hw_mut().rx_events.push(WifiRxEvent::BeaconOrProbe {
            frame: build_test_beacon(bssid, "FailCloseLab", 100, true, Some(&rsn)),
            freq_mhz: 5500,
            rssi_dbm: -48,
        });
        ctrl.hw_mut().rx_events.push(WifiRxEvent::ScanComplete);
        ctrl.poll_once(200, || Ok(snonce));
        ctrl.hw_mut().rx_events.push(WifiRxEvent::Mgmt {
            frame: build_mgmt_resp(FC_SUBTYPE_AUTH, bssid, sta_mac, &[0, 0, 2, 0, 0, 0]),
        });
        ctrl.hw_mut().rx_events.push(WifiRxEvent::Mgmt {
            frame: build_mgmt_resp(
                FC_SUBTYPE_ASSOC_RESP,
                bssid,
                sta_mac,
                &[0x01, 0x04, 0x00, 0x00, 0x03, 0xC0],
            ),
        });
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
        };
        let mut m3_plain = rsn.clone();
        m3_plain.extend_from_slice(&build_gtk_kde(2, &gtk));
        let mut rsc8 = [0u8; 8];
        rsc8[..6].copy_from_slice(&expected_rsc);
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
            key_rsc: rsc8,
            key_mic: [0; 16],
            key_data: aes_key_wrap(&ap_ptk.kek, &pad_key_data_for_aes_kw(m3_plain)).unwrap(),
        };
        ctrl.hw_mut().rx_events.push(WifiRxEvent::Eapol {
            src_mac: bssid,
            payload: m1.serialize(None),
            was_protected: false,
        });
        ctrl.hw_mut().rx_events.push(WifiRxEvent::Eapol {
            src_mac: bssid,
            payload: m3.serialize(Some(&ap_ptk.kck)),
            was_protected: false,
        });
        ctrl.poll_once(300, || Ok(snonce));
    };

    // Case 1: PTK install fails -> batch aborts before GTK/SetDataPortOpen, port stays closed,
    // error is retained, BSS/keys torn down, and TX/RX refuse data.
    let mut hw1 = FakeWifiHw::new(sta_mac);
    hw1.fail_ptk = true;
    let mut ctrl1 = WifiController::new(hw1);
    drive_to_m3(&mut ctrl1);
    assert!(!ctrl1.is_data_port_open());
    assert!(!ctrl1.mlme().is_data_port_open());
    assert_eq!(ctrl1.mlme().state(), MlmeState::Backoff);
    assert!(
        ctrl1
            .last_error()
            .as_deref()
            .is_some_and(|e| e.contains("simulated PTK firmware rejection")),
        "expected retained PTK failure error, got {:?}",
        ctrl1.last_error()
    );
    assert!(ctrl1.hw().installed_gtk_rsc.is_none());
    assert!(!ctrl1.hw().has_active_bss());
    assert!(ctrl1.hw().teardown_calls >= 1);
    assert!(!ctrl1.send_eth_frame(&[0xFF; 60]));
    assert!(ctrl1.hw().tx_eth_frames.is_empty());

    // Case 2: GTK install fails -> PTK cleared, port stays closed, error retained, no plaintext TX.
    let mut hw2 = FakeWifiHw::new(sta_mac);
    hw2.fail_gtk = true;
    let mut ctrl2 = WifiController::new(hw2);
    drive_to_m3(&mut ctrl2);
    assert!(!ctrl2.is_data_port_open());
    assert!(!ctrl2.hw().is_ptk_installed());
    assert!(!ctrl2.hw().is_gtk_installed());
    assert!(
        ctrl2
            .last_error()
            .as_deref()
            .is_some_and(|e| e.contains("simulated GTK firmware rejection"))
    );
    assert!(!ctrl2.send_eth_frame(&[0xFF; 60]));
    assert!(ctrl2.hw().tx_eth_frames.is_empty());

    // Case 3: Successful WPA2 join preserves authenticated GTK RSC, opens port only after keys,
    // transmits strictly protected data, and drops unprotected RX ordinary data frames.
    let mut ctrl3 = WifiController::new(FakeWifiHw::new(sta_mac));
    drive_to_m3(&mut ctrl3);
    assert!(ctrl3.is_data_port_open());
    assert_eq!(ctrl3.hw().installed_gtk_rsc, Some(expected_rsc));
    assert_eq!(ctrl3.last_error(), None);
    assert!(ctrl3.send_eth_frame(&[0xAA; 60]));
    assert_eq!(ctrl3.hw().tx_eth_frames.len(), 1);
    assert!(
        ctrl3.hw().tx_eth_frames[0].1,
        "WPA2 TX data must be protected"
    );

    // Unprotected RX ordinary data frame MUST be dropped; protected RX frame accepted.
    ctrl3.hw_mut().rx_events.push(WifiRxEvent::EthData {
        frame: vec![0x11; 60],
        was_protected: false,
    });
    ctrl3.hw_mut().rx_events.push(WifiRxEvent::EthData {
        frame: vec![0x22; 60],
        was_protected: true,
    });
    ctrl3.poll_once(400, || Ok(snonce));
    assert_eq!(ctrl3.rx_unprotected_drops(), 1);
    assert_eq!(ctrl3.pop_rx_eth(), Some(vec![0x22; 60]));
    assert_eq!(ctrl3.pop_rx_eth(), None);

    // Queue a valid RX frame, then fail a Group Key rotation -> stale RX queue MUST be cleared,
    // data port closed, and hardware error retained.
    ctrl3.hw_mut().rx_events.push(WifiRxEvent::EthData {
        frame: vec![0x33; 60],
        was_protected: true,
    });
    ctrl3.poll_once(450, || Ok(snonce));
    assert_eq!(ctrl3.rx_queue_len(), 1);
    ctrl3.hw_mut().fail_gtk = true;
    let new_gtk = [0x99u8; 16];
    let g1 = EapolKeyFrame {
        version: 2,
        desc_type: EAPOL_DESC_TYPE_RSN,
        key_info: KEY_INFO_VERSION_HMAC_SHA1_AES
            | KEY_INFO_ACK
            | KEY_INFO_MIC
            | KEY_INFO_SECURE
            | KEY_INFO_ENC_KEY_DATA,
        key_len: 16,
        replay_counter: 5,
        nonce: [0; 32],
        key_iv: [0; 16],
        key_rsc: [0x05, 0, 0, 0, 0, 0, 0, 0],
        key_mic: [0; 16],
        key_data: aes_key_wrap(
            &ap_ptk.kek,
            &pad_key_data_for_aes_kw(build_gtk_kde(3, &new_gtk)),
        )
        .unwrap(),
    };
    ctrl3.hw_mut().rx_events.push(WifiRxEvent::Eapol {
        src_mac: bssid,
        payload: g1.serialize(Some(&ap_ptk.kck)),
        was_protected: true,
    });
    ctrl3.poll_once(500, || Ok(snonce));
    assert_eq!(
        ctrl3.rx_queue_len(),
        0,
        "stale RX frames must be cleared on key failure"
    );
    assert!(!ctrl3.is_data_port_open());
    assert!(
        ctrl3
            .last_error()
            .as_deref()
            .is_some_and(|e| e.contains("simulated GTK firmware rejection"))
    );
    assert!(!ctrl3.send_eth_frame(&[0xBB; 60]));
    assert_eq!(ctrl3.hw().tx_eth_frames.len(), 1);
}

#[test]
fn controller_rng_scoped_to_wpa2_and_deferred_until_backoff_deadline() {
    use cranos_runtime::wifi::controller::{WifiController, WifiHardware, WifiRxEvent};

    struct MinimalHw {
        mac: [u8; 6],
        active_bss: bool,
        rx_events: Vec<WifiRxEvent>,
    }

    impl WifiHardware for MinimalHw {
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
            _link: cranos_runtime::wifi::frame::AssocLinkConfig,
        ) -> Result<(), String> {
            Ok(())
        }
        fn send_mgmt(&mut self, _frame: &[u8]) -> Result<(), String> {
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
        fn send_eth_frame(&mut self, _eth_frame: &[u8], _protected: bool) -> bool {
            true
        }
        fn install_pairwise_key(&mut self, _tk: [u8; 16]) -> Result<(), String> {
            Ok(())
        }
        fn install_group_key(
            &mut self,
            _key_id: u8,
            _gtk: [u8; 16],
            _rsc: [u8; 6],
        ) -> Result<(), String> {
            Ok(())
        }
        fn clear_keys(&mut self) {}
        fn teardown_bss(&mut self) {
            self.active_bss = false;
        }
        fn has_active_bss(&self) -> bool {
            self.active_bss
        }
        fn is_ptk_installed(&self) -> bool {
            false
        }
        fn is_gtk_installed(&self) -> bool {
            false
        }
        fn poll_events(&mut self, out: &mut Vec<WifiRxEvent>) {
            out.append(&mut self.rx_events);
        }
    }

    let bssid = [0xAA, 0xBB, 0xCC, 0x77, 0x88, 0x99];
    let sta_mac = [0x02, 0x22, 0x33, 0x44, 0x55, 0x66];

    // 1. Open network: backoff polls and retry must NEVER invoke hardware RNG and must succeed
    //    even if the RNG callback always fails.
    let mut open_ctrl = WifiController::new(MinimalHw {
        mac: sta_mac,
        active_bss: false,
        rx_events: Vec::new(),
    });
    let open_profile = WifiProfile::open("OpenCafe", false).unwrap();
    open_ctrl.connect(open_profile, [0; 32], 100);
    // Empty scan completes -> enters Backoff (deadline = 200 + INITIAL_BACKOFF_NS).
    open_ctrl.hw_mut().rx_events.push(WifiRxEvent::ScanComplete);
    let mut open_rng_calls = 0usize;
    open_ctrl.poll_once(200, || {
        open_rng_calls += 1;
        Err(String::from("hardware RNG unavailable"))
    });
    assert_eq!(open_ctrl.mlme().state(), MlmeState::Backoff);
    assert_eq!(open_rng_calls, 0);

    // Poll before deadline AND at/after deadline: Open retry never calls RNG and transitions to Scanning.
    for t in [500, 1_000_000, 200 + INITIAL_BACKOFF_NS - 1] {
        open_ctrl.poll_once(t, || {
            open_rng_calls += 1;
            Err(String::from("hardware RNG unavailable"))
        });
        assert_eq!(open_ctrl.mlme().state(), MlmeState::Backoff);
    }
    open_ctrl.poll_once(200 + INITIAL_BACKOFF_NS, || {
        open_rng_calls += 1;
        Err(String::from("hardware RNG unavailable"))
    });
    assert_eq!(open_rng_calls, 0);
    assert_eq!(open_ctrl.mlme().state(), MlmeState::Scanning);

    // Complete Open association and confirm data port opens without hardware RNG.
    open_ctrl
        .hw_mut()
        .rx_events
        .push(WifiRxEvent::BeaconOrProbe {
            frame: build_test_beacon(bssid, "OpenCafe", 6, false, None),
            freq_mhz: 2437,
            rssi_dbm: -45,
        });
    open_ctrl.hw_mut().rx_events.push(WifiRxEvent::ScanComplete);
    open_ctrl.poll_once(200 + INITIAL_BACKOFF_NS + 10, || {
        open_rng_calls += 1;
        Err(String::from("hardware RNG unavailable"))
    });
    open_ctrl.hw_mut().rx_events.push(WifiRxEvent::Mgmt {
        frame: build_mgmt_resp(FC_SUBTYPE_AUTH, bssid, sta_mac, &[0, 0, 2, 0, 0, 0]),
    });
    open_ctrl.hw_mut().rx_events.push(WifiRxEvent::Mgmt {
        frame: build_mgmt_resp(
            FC_SUBTYPE_ASSOC_RESP,
            bssid,
            sta_mac,
            &[0x01, 0x00, 0x00, 0x00, 0x02, 0xC0],
        ),
    });
    open_ctrl.poll_once(200 + INITIAL_BACKOFF_NS + 20, || {
        open_rng_calls += 1;
        Err(String::from("hardware RNG unavailable"))
    });
    assert_eq!(open_rng_calls, 0);
    assert!(open_ctrl.is_data_port_open());

    // 2. WPA2 network: polls before backoff deadline must NOT consume RNG entropy;
    //    at deadline RNG failure fails closed (stays in Backoff, retains error), and once RNG
    //    succeeds it consumes exactly one fresh SNonce and starts rescan.
    let mut wpa2_ctrl = WifiController::new(MinimalHw {
        mac: sta_mac,
        active_bss: false,
        rx_events: Vec::new(),
    });
    let wpa2_profile =
        WifiProfile::from_passphrase("SecureLab", "SYNTHETIC-TEST-SECRET-1111", false).unwrap();
    wpa2_ctrl.connect(wpa2_profile, [0x11; 32], 100);
    wpa2_ctrl.hw_mut().rx_events.push(WifiRxEvent::ScanComplete);
    let mut wpa2_rng_calls = 0usize;
    wpa2_ctrl.poll_once(200, || {
        wpa2_rng_calls += 1;
        Ok([0x22; 32])
    });
    assert_eq!(wpa2_ctrl.mlme().state(), MlmeState::Backoff);
    assert_eq!(wpa2_rng_calls, 0);

    // 5 polls before deadline -> 0 RNG calls.
    for step in 1..=5 {
        wpa2_ctrl.poll_once(200 + step * 100_000_000, || {
            wpa2_rng_calls += 1;
            Ok([0x33; 32])
        });
        assert_eq!(wpa2_ctrl.mlme().state(), MlmeState::Backoff);
    }
    assert_eq!(
        wpa2_rng_calls, 0,
        "Backoff polls before deadline must not consume hardware RNG entropy"
    );

    // At deadline with failing RNG -> 1 RNG call, fail closed in Backoff with retained error.
    let due_ns = 200 + INITIAL_BACKOFF_NS;
    wpa2_ctrl.poll_once(due_ns, || {
        wpa2_rng_calls += 1;
        Err(String::from("RDSEED/RDRAND unavailable"))
    });
    assert_eq!(wpa2_rng_calls, 1);
    assert_eq!(wpa2_ctrl.mlme().state(), MlmeState::Backoff);
    assert!(!wpa2_ctrl.is_data_port_open());
    assert!(
        wpa2_ctrl
            .last_error()
            .as_deref()
            .is_some_and(|e| e.contains("RDSEED/RDRAND unavailable"))
    );

    // Next poll with working RNG -> 1 more RNG call, advances cleanly into Scanning.
    wpa2_ctrl.poll_once(due_ns + 1, || {
        wpa2_rng_calls += 1;
        Ok([0x44; 32])
    });
    assert_eq!(wpa2_rng_calls, 2);
    assert_eq!(wpa2_ctrl.mlme().state(), MlmeState::Scanning);
}

#[test]
fn wifi_ht_vht_negotiation_assoc_ies_and_qos_encap() {
    use cranos_runtime::wifi::frame::{
        AssocLinkConfig, ChannelWidth, FC_FROM_DS, FC_SUBTYPE_ASSOC_RESP, FC_SUBTYPE_BEACON,
        FC_SUBTYPE_QOS_DATA, FC_TO_DS, FC_TYPE_DATA, FC_TYPE_MGMT, HT_CAP_LDPC, HT_CAP_RX_STBC_1SS,
        HT_CAP_SGI_20, HT_CAP_SGI_40, HT_CAP_SUPP_WIDTH_40, MgmtResponse, SecondaryChannel,
        VHT_CAP_MAX_AMPDU_SHIFT, VHT_CAP_RX_LDPC, VHT_CAP_RX_STBC_1SS, VHT_CAP_SGI_80, WifiMode,
        build_assoc_req, decap_80211_data_to_eth_frames, encap_eth_to_80211_qos_data,
        parse_beacon_or_probe, parse_mgmt_response,
    };

    let bssid = [0xAA, 0xBB, 0xCC, 0x11, 0x22, 0x33];
    let sta_mac = [0x10, 0x20, 0x30, 0x40, 0x50, 0x60];

    let append_ht_ies = |buf: &mut Vec<u8>, pri_ch: u8, sco_byte: u8, mcs: [u8; 2]| {
        let mut ht_cap = [0u8; 26];
        let caps: u16 =
            HT_CAP_LDPC | HT_CAP_SUPP_WIDTH_40 | HT_CAP_SGI_20 | HT_CAP_SGI_40 | HT_CAP_RX_STBC_1SS;
        ht_cap[0..2].copy_from_slice(&caps.to_le_bytes());
        ht_cap[2] = (5 << 2) | 3;
        ht_cap[3] = mcs[0];
        ht_cap[4] = mcs[1];
        buf.push(45);
        buf.push(26);
        buf.extend_from_slice(&ht_cap);

        let mut ht_op = [0u8; 22];
        ht_op[0] = pri_ch;
        ht_op[1] = sco_byte;
        buf.push(61);
        buf.push(22);
        buf.extend_from_slice(&ht_op);
    };
    let append_vht_ies = |buf: &mut Vec<u8>, mcs_map: u16, op_width: u8, seg0: u8| {
        let mut vht_cap = [0u8; 12];
        let caps: u32 =
            VHT_CAP_RX_LDPC | VHT_CAP_SGI_80 | VHT_CAP_RX_STBC_1SS | (7 << VHT_CAP_MAX_AMPDU_SHIFT);
        vht_cap[0..4].copy_from_slice(&caps.to_le_bytes());
        vht_cap[4..6].copy_from_slice(&mcs_map.to_le_bytes());
        vht_cap[8..10].copy_from_slice(&mcs_map.to_le_bytes());
        buf.push(191);
        buf.push(12);
        buf.extend_from_slice(&vht_cap);

        let vht_op = [op_width, seg0, 0, 0xFF, 0xFF];
        buf.push(192);
        buf.push(5);
        buf.extend_from_slice(&vht_op);
    };
    let append_wmm_ie = |buf: &mut Vec<u8>| {
        buf.extend_from_slice(&[221, 7, 0x00, 0x50, 0xF2, 0x02, 0x01, 0x01, 0x00]);
    };

    // 1) 5 GHz channel 100 (5500 MHz), 80 MHz VHT 2x2 AP (center 106, SCA + 40 MHz allowed)
    let mut beacon = Vec::new();
    beacon.extend_from_slice(&(FC_TYPE_MGMT | FC_SUBTYPE_BEACON).to_le_bytes());
    beacon.extend_from_slice(&0u16.to_le_bytes());
    beacon.extend_from_slice(&[0xFF; 6]);
    beacon.extend_from_slice(&bssid);
    beacon.extend_from_slice(&bssid);
    beacon.extend_from_slice(&0u16.to_le_bytes());
    beacon.extend_from_slice(&[0u8; 8]); // timestamp
    beacon.extend_from_slice(&100u16.to_le_bytes()); // beacon interval
    beacon.extend_from_slice(&0x0401u16.to_le_bytes()); // ESS
    beacon.extend_from_slice(&[0, 5, b'V', b'h', b't', b'A', b'p']);
    beacon.extend_from_slice(&[1, 8, 0x8C, 0x12, 0x98, 0x24, 0xB0, 0x48, 0x60, 0x6C]);
    append_ht_ies(&mut beacon, 100, 0x05, [0xFF, 0xFF]); // SCA (1) | sta_width_40 (4)
    append_vht_ies(&mut beacon, 0xFFFA, 1, 106); // 80 MHz, center 106, 2SS MCS 0..9
    append_wmm_ie(&mut beacon);

    let bss = parse_beacon_or_probe(&beacon, 5500, -45, 1_000).expect("5 GHz VHT beacon");
    assert!(bss.wmm);
    assert!(bss.ht.is_some());
    assert!(bss.vht.is_some());

    // AssocReq must include HT Cap (45), VHT Cap (191), and WMM (221).
    let assoc_req = build_assoc_req(&bss, sta_mac, 7, None);
    let mut ie_ids = Vec::new();
    let mut off = 28usize; // 24 hdr + 2 cap + 2 listen_interval
    while off + 2 <= assoc_req.len() {
        let id = assoc_req[off];
        let len = assoc_req[off + 1] as usize;
        ie_ids.push(id);
        if id == 45 {
            assert_eq!(len, 26);
            // SMPS disabled (bits 2..3 == 3) and 2SS MCS 0..15 advertised
            let cap = u16::from_le_bytes([assoc_req[off + 2], assoc_req[off + 3]]);
            assert_eq!((cap >> 2) & 0x3, 3);
            assert_eq!(&assoc_req[off + 5..off + 7], &[0xFF, 0xFF]);
        }
        off += 2 + len;
    }
    assert!(ie_ids.contains(&45), "AssocReq missing HT Capabilities IE");
    assert!(
        ie_ids.contains(&191),
        "AssocReq missing VHT Capabilities IE"
    );
    assert!(ie_ids.contains(&221), "AssocReq missing WMM Info IE");

    // AssocResp confirming VHT + HT (omitting VHT Op to test Beacon fallback for center_freq_seg0)
    let mut assoc_resp = Vec::new();
    assoc_resp.extend_from_slice(&(FC_TYPE_MGMT | FC_SUBTYPE_ASSOC_RESP).to_le_bytes());
    assoc_resp.extend_from_slice(&0u16.to_le_bytes());
    assoc_resp.extend_from_slice(&sta_mac);
    assoc_resp.extend_from_slice(&bssid);
    assoc_resp.extend_from_slice(&bssid);
    assoc_resp.extend_from_slice(&0u16.to_le_bytes());
    assoc_resp.extend_from_slice(&0x0401u16.to_le_bytes());
    assoc_resp.extend_from_slice(&0u16.to_le_bytes()); // status 0
    assoc_resp.extend_from_slice(&(0xC000u16 | 9).to_le_bytes()); // AID 9
    append_ht_ies(&mut assoc_resp, 100, 0x05, [0xFF, 0xFF]);
    append_vht_ies(&mut assoc_resp, 0xFFFA, 1, 106);
    append_wmm_ie(&mut assoc_resp);

    let MgmtResponse::AssocResp {
        aid, wmm, ht, vht, ..
    } = parse_mgmt_response(&assoc_resp).expect("AssocResp")
    else {
        panic!("expected AssocResp");
    };
    assert_eq!(aid, 9);
    let link = AssocLinkConfig::negotiate(&bss, wmm, ht, vht);
    assert_eq!(link.mode, WifiMode::Vht);
    assert_eq!(link.width, ChannelWidth::Mhz80);
    assert_eq!(link.vht_center_chan, 106);
    assert!(link.qos && link.sgi_80 && link.rx_ldpc && link.rx_stbc);
    assert_eq!(link.max_phy_mbps(2), 866);
    assert_eq!(link.max_phy_mbps(1), 433);

    // 2) AP declines HT/VHT in AssocResp (no HT/VHT IEs) -> graceful fallback to Legacy 20 MHz 54 Mbps
    let legacy = AssocLinkConfig::negotiate(&bss, false, None, None);
    assert_eq!(legacy.mode, WifiMode::Legacy);
    assert_eq!(legacy.width, ChannelWidth::Mhz20);
    assert_eq!(legacy.max_phy_mbps(2), 54);

    // 2b) Quirky AP with empty MCS masks or invalid 80 MHz center channel fails closed to safe modes.
    let mut empty_ht = ht.unwrap();
    empty_ht.rx_mcs_mask = [0, 0];
    assert_eq!(
        AssocLinkConfig::negotiate(&bss, true, Some(empty_ht), vht).mode,
        WifiMode::Legacy
    );
    let mut empty_vht = vht.unwrap();
    empty_vht.rx_mcs_map = 0xFFFF;
    let fallback_ht = AssocLinkConfig::negotiate(&bss, true, ht, Some(empty_vht));
    assert_eq!(fallback_ht.mode, WifiMode::Ht);
    assert_eq!(fallback_ht.width, ChannelWidth::Mhz40);
    let mut bad_center = vht.unwrap();
    bad_center.center_freq_seg0 = 155; // invalid for primary ch 100
    let fallback_40 = AssocLinkConfig::negotiate(&bss, true, ht, Some(bad_center));
    assert_eq!(fallback_40.mode, WifiMode::Vht);
    assert_eq!(fallback_40.width, ChannelWidth::Mhz40);
    // AssocResp omitting HT Op / VHT Op still inherits op channel geometry from the scanned Beacon.
    let mut ht_no_op = ht.unwrap();
    ht_no_op.has_op = false;
    let mut vht_no_op = vht.unwrap();
    vht_no_op.has_op = false;
    let inherited = AssocLinkConfig::negotiate(&bss, true, Some(ht_no_op), Some(vht_no_op));
    assert_eq!(inherited.mode, WifiMode::Vht);
    assert_eq!(inherited.width, ChannelWidth::Mhz80);
    assert_eq!(inherited.vht_center_chan, 106);

    // 3) 2.4 GHz HT 40 MHz AP -> AssocReq omits VHT IE, link negotiates HT 40 MHz 300 Mbps
    let mut bss_24 = bss.clone();
    bss_24.channel = 6;
    bss_24.freq_mhz = 2437;
    let assoc_24 = build_assoc_req(&bss_24, sta_mac, 8, None);
    let mut off = 28usize;
    let mut saw_ht = false;
    let mut saw_vht = false;
    while off + 2 <= assoc_24.len() {
        let id = assoc_24[off];
        let len = assoc_24[off + 1] as usize;
        if id == 45 {
            saw_ht = true;
        }
        if id == 191 {
            saw_vht = true;
        }
        off += 2 + len;
    }
    assert!(
        saw_ht && !saw_vht,
        "2.4 GHz AssocReq must send HT without VHT"
    );
    let link_24 = AssocLinkConfig::negotiate(&bss_24, true, ht, vht);
    assert_eq!(link_24.mode, WifiMode::Ht);
    assert_eq!(link_24.width, ChannelWidth::Mhz40);
    assert_eq!(link_24.secondary_channel, SecondaryChannel::Above);
    assert_eq!(link_24.max_phy_mbps(2), 300);

    // 4) QoS Data encapsulation produces a 26-byte QoS header (TID 0) that decapsulates cleanly.
    let mut eth = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x01];
    eth.extend_from_slice(&sta_mac);
    eth.extend_from_slice(&[0x08, 0x00, 0x45, 0x00, 0x00, 0x14]);
    let mut qos_frame = encap_eth_to_80211_qos_data(bssid, &eth, 42, 0, false).unwrap();
    let fc = u16::from_le_bytes([qos_frame[0], qos_frame[1]]);
    assert_eq!(fc & 0x00FC, FC_TYPE_DATA | FC_SUBTYPE_QOS_DATA);
    assert_eq!(fc & FC_TO_DS, FC_TO_DS);
    assert_eq!(u16::from_le_bytes([qos_frame[24], qos_frame[25]]), 0);
    // Rewrite ToDS -> FromDS and swap Addr1/Addr3 to verify decap round-trip
    let rx_fc = (fc & !FC_TO_DS) | FC_FROM_DS;
    qos_frame[0..2].copy_from_slice(&rx_fc.to_le_bytes());
    qos_frame[4..10].copy_from_slice(&eth[0..6]);
    qos_frame[10..16].copy_from_slice(&bssid);
    qos_frame[16..22].copy_from_slice(&sta_mac);
    let decapped = decap_80211_data_to_eth_frames(&qos_frame);
    assert_eq!(decapped, vec![eth]);
}
