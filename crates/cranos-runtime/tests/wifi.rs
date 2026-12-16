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
    assert_eq!(mlme.state(), MlmeState::Connected);
    assert!(mlme.is_data_port_open());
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
