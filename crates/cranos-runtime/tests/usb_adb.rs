use cranos_runtime::usb_adb::{
    A_CNXN, ADB_HEADER_BYTES, ADB_MAX_DATA, ADB_VERSION, AdbHeader, adb_checksum, base64_decode,
    base64_encode, build_auth_digest_info, decode_pem_der, encode_android_rsa_pubkey,
    encode_sync_data, encode_sync_done, encode_sync_quit, encode_sync_send, needs_usb_zlp,
    parse_adb_config, parse_sync_status, parse_usb_string_utf16le,
};
use cranos_runtime::usb_ncm::parse_ncm_config;

#[test]
fn parses_composite_quest3_ncm_and_adb_interfaces_simultaneously() {
    // Realistic Meta Quest 3 (2833:5018) composite descriptor:
    // Interface 0: CDC-NCM Comm (02:0d:00), Interface 1 alt 0/1: CDC-NCM Data (0a:00:01),
    // Interface 2: ADB (ff:42:01) with Bulk OUT 0x02 (512B) + Bulk IN 0x82 (512B) + SS burst.
    let cfg: &[u8] = &[
        // Config descriptor (9B)
        9, 2, 0, 0, 3, 1, 0, 0xC0, 250,
        // Iface 0: CDC-NCM Comm
        9, 4, 0, 0, 1, 0x02, 0x0D, 0x00, 0,
        // CDC Ethernet Networking functional desc (MAC string idx = 7)
        13, 0x24, 0x0F, 7, 0, 0, 0, 0, 0xEA, 0x05, 0, 0, 0,
        // Interrupt IN EP
        7, 5, 0x81, 0x03, 16, 0, 9,
        // Iface 1 alt 0: CDC Data (0 EPs)
        9, 4, 1, 0, 0, 0x0A, 0x00, 0x01, 0,
        // Iface 1 alt 1: CDC Data (2 Bulk EPs)
        9, 4, 1, 1, 2, 0x0A, 0x00, 0x01, 0,
        7, 5, 0x83, 0x02, 0x00, 0x02, 0,
        7, 5, 0x03, 0x02, 0x00, 0x02, 0,
        // Iface 2: ADB (FF:42:01)
        9, 4, 2, 0, 2, 0xFF, 0x42, 0x01, 8,
        // Bulk OUT 0x02, MPS=1024, SS companion burst=7
        7, 5, 0x02, 0x02, 0x00, 0x04, 0,
        6, 0x30, 7, 0, 0, 0,
        // Bulk IN 0x82, MPS=1024, SS companion burst=5
        7, 5, 0x82, 0x02, 0x00, 0x04, 0,
        6, 0x30, 5, 0, 0, 0,
    ];

    let ncm = parse_ncm_config(cfg).expect("NCM config should parse");
    assert_eq!(ncm.bulk_in_ep, 0x83);
    assert_eq!(ncm.bulk_out_ep, 0x03);

    let adb = parse_adb_config(cfg).expect("ADB config should parse");
    assert_eq!(adb.iface, 2);
    assert_eq!(adb.alt, 0);
    assert_eq!(adb.bulk_out_ep, 0x02);
    assert_eq!(adb.bulk_out_mps, 1024);
    assert_eq!(adb.bulk_out_burst, 7);
    assert_eq!(adb.bulk_in_ep, 0x82);
    assert_eq!(adb.bulk_in_mps, 1024);
    assert_eq!(adb.bulk_in_burst, 5);
}

#[test]
fn header_roundtrip_validation_and_zlp_rule() {
    let payload = b"host::cranos\0";
    let hdr = AdbHeader::for_payload(A_CNXN, ADB_VERSION, ADB_MAX_DATA, payload);
    assert_eq!(hdr.data_check, adb_checksum(payload));
    let raw = hdr.encode();
    assert_eq!(raw.len(), ADB_HEADER_BYTES);
    assert_eq!(AdbHeader::decode(&raw, ADB_MAX_DATA).unwrap(), hdr);

    // Corrupted magic must fail closed.
    let mut bad_magic = raw;
    bad_magic[20] ^= 1;
    assert!(AdbHeader::decode(&bad_magic, ADB_MAX_DATA).is_err());

    // Oversized length must fail closed.
    assert!(AdbHeader::decode(&raw, 4).is_err());

    assert!(!needs_usb_zlp(0, 512));
    assert!(!needs_usb_zlp(24, 512));
    assert!(needs_usb_zlp(512, 512));
    assert!(needs_usb_zlp(1024, 512));
    assert!(!needs_usb_zlp(512, 1024));
    assert!(needs_usb_zlp(1024, 1024));
}

#[test]
fn auth_digest_pem_and_android_pubkey_encoding() {
    let tok = [0xABu8; 20];
    let di = build_auth_digest_info(&tok).unwrap();
    assert_eq!(&di[..15], &[0x30, 0x21, 0x30, 0x09, 0x06, 0x05, 0x2b, 0x0e, 0x03, 0x02, 0x1a, 0x05, 0x00, 0x04, 0x14]);
    assert_eq!(&di[15..], &tok);
    assert!(build_auth_digest_info(&[0u8; 19]).is_err());

    let sample = b"hello cranos adb";
    let pem = format!(
        "-----BEGIN PRIVATE KEY-----\n{}\n-----END PRIVATE KEY-----\n",
        base64_encode(sample)
    );
    let (label, der) = decode_pem_der(pem.as_bytes()).unwrap();
    assert_eq!(label, "PRIVATE KEY");
    assert_eq!(der, sample);

    // Synthesize a valid odd 2048-bit modulus and check Android RSAPublicKey binary layout (524 bytes).
    let mut modulus = [0u8; 256];
    modulus[0] = 0xC3;
    modulus[255] = 0x05;
    let pub_wire = encode_android_rsa_pubkey(&modulus, 65537, "cranos@host").unwrap();
    assert_eq!(*pub_wire.last().unwrap(), 0);
    let pub_str = core::str::from_utf8(&pub_wire[..pub_wire.len() - 1]).unwrap();
    let (b64_part, comment) = pub_str.split_once(' ').unwrap();
    assert_eq!(comment, "cranos@host");
    let raw = base64_decode(b64_part.as_bytes()).unwrap();
    assert_eq!(raw.len(), 524);
    assert_eq!(u32::from_le_bytes(raw[0..4].try_into().unwrap()), 64);
    let n0inv = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    let n0 = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    assert_eq!(n0, 0x05);
    // Android Montgomery property: n0 * n0inv ≡ -1 (mod 2^32) -> wrapping_mul == u32::MAX.
    assert_eq!(n0.wrapping_mul(n0inv), u32::MAX);
    assert_eq!(u32::from_le_bytes(raw[520..524].try_into().unwrap()), 65537);
}

#[test]
fn sync_framing_and_usb_serial_string_decoding() {
    let send = encode_sync_send("/data/local/tmp/a.apk", 0o100644);
    assert_eq!(&send[..4], b"SEND");
    let data = encode_sync_data(b"payload").unwrap();
    assert_eq!(&data[..4], b"DATA");
    assert_eq!(&encode_sync_done(1234)[..4], b"DONE");
    assert_eq!(&encode_sync_quit()[..4], b"QUIT");
    assert!(parse_sync_status(b"OKAY\0\0\0\0").is_ok());
    let err = parse_sync_status(b"FAIL\x04\0\0\0nope").unwrap_err();
    assert!(err.contains("nope"));

    let desc = [10u8, 3, b'Q', 0, b'3', 0, b'O', 0, b'K', 0];
    assert_eq!(parse_usb_string_utf16le(&desc).as_deref(), Some("Q3OK"));
}
