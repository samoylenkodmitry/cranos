use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, SegmentSnapshot, SnapshotChunkDesc, SnapshotManifest, VcpuSnapshot,
    decode_manifest, encode_manifest,
};

#[test]
fn cransnp1_manifest_round_trips_and_detects_corruption() {
    let manifest = SnapshotManifest {
        name: String::from("venus/chrome"),
        mem_mib: 4096,
        tsc_hz: 3_500_000_000,
        vcpus: vec![VcpuSnapshot {
            vcpu_id: 0,
            rax: 0x1111_2222_3333_4444,
            rip: 0x0000_0000_0100_0200,
            rsp: 0x0000_0000_0009_0000,
            rflags: 0x202,
            cr0: 0x8005_0033,
            cr3: 0x0000_0000_0020_0000,
            cr4: 0x0000_06F8,
            efer: 0x0000_0D01,
            cs: SegmentSnapshot {
                selector: 0x08,
                attrib: 0x029B,
                limit: 0xFFFF_FFFF,
                base: 0,
            },
            xcr0: 0x7,
            xsave: vec![0xA5; 576],
            ..VcpuSnapshot::default()
        }],
        device: DeviceSnapshot {
            pic_master_imr: 0xF8,
            pic_slave_imr: 0xFF,
            pic_master_vec: 0x20,
            pic_slave_vec: 0x28,
            uart_ier: 0x01,
            uart_lcr: 0x03,
        },
        chunks: vec![
            SnapshotChunkDesc {
                chunk_idx: 0,
                gpa: 0,
                byte_len: 2 << 20,
                sha256: [0x11; 32],
            },
            SnapshotChunkDesc {
                chunk_idx: 4,
                gpa: 8 << 20,
                byte_len: 2 << 20,
                sha256: [0x22; 32],
            },
        ],
    };

    let bytes = encode_manifest(&manifest).unwrap();
    let decoded = decode_manifest(&bytes).unwrap();
    assert_eq!(decoded, manifest);

    // Flipping any byte must fail SHA-256 verification.
    let mut corrupt = bytes.clone();
    corrupt[16] ^= 0x01;
    assert!(decode_manifest(&corrupt).is_err());

    // Truncation must fail.
    assert!(decode_manifest(&bytes[..bytes.len() - 5]).is_err());
}
