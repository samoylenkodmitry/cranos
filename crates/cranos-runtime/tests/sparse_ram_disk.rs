use cranos_runtime::builder::{decode_application, decode_output, pack_workspace_into};
use cranos_runtime::sparse_ram_disk::SparseRamDisk;

#[test]
fn new_disk_reports_full_capacity_without_allocating_and_reads_zeroes() {
    let disk = SparseRamDisk::new(8 << 20);
    assert_eq!(disk.capacity(), 8 << 20);
    assert_eq!(disk.byte_len(), 8 << 20);
    assert_eq!(disk.allocated_bytes(), 0);
    assert!(disk.as_written_bytes().is_empty());

    let page = disk.read_vec(4096, 4096).expect("in-bounds zero read");
    assert!(page.iter().all(|&b| b == 0));
    assert_eq!(disk.allocated_bytes(), 0);
    assert!(disk.read_vec(8 << 20, 1).is_none());
}

#[test]
fn pack_workspace_allocates_only_exact_archive_and_matches_dense_bytes() {
    let files: &[(&str, &[u8])] = &[
        (".cmd.sh", b"#!/bin/sh\necho ok\n"),
        ("open/hello.txt", b"world\0"),
    ];
    let mut sparse = SparseRamDisk::new(8 << 20);
    let packed_len = sparse.pack_workspace(files).expect("pack sparse");
    assert_eq!(sparse.allocated_bytes(), packed_len);
    assert!(packed_len < 128);

    let mut dense = vec![0u8; 4096];
    let dense_len = pack_workspace_into(files, &mut dense).expect("pack dense");
    assert_eq!(packed_len, dense_len);

    let mut read_back = vec![0xAAu8; 4096];
    assert!(sparse.read_into(0, &mut read_back));
    assert_eq!(read_back, dense);
}

#[test]
fn guest_writes_extend_prefix_and_roundtrip_through_crws_decoders() {
    let mut disk = SparseRamDisk::new(8 << 20);
    let mut archive = vec![0u8; 512];
    let out_len = pack_workspace_into(
        &[(".vm_status.txt", b"0\n"), ("out/bin.dat", b"abc\0\0")],
        &mut archive,
    )
    .expect("pack output");

    // Simulate sector-aligned virtio-blk write of the guest's output archive.
    assert!(disk.write(0, &archive[..512]));
    assert_eq!(disk.allocated_bytes(), 512);
    assert!(out_len <= 512);

    let decoded_app = decode_application(disk.as_written_bytes(), Some(0)).expect("decode app");
    assert_eq!(decoded_app[0], (".vm_status.txt".into(), b"0\n".to_vec()));
    assert_eq!(decoded_app[1], ("out/bin.dat".into(), b"abc\0\0".to_vec()));

    let decoded_out = decode_output(disk.as_written_bytes(), Some(0)).expect("decode output");
    assert_eq!(decoded_out, decoded_app);

    // Out-of-bounds writes fail closed without mutating length.
    assert!(!disk.write((8 << 20) - 2, b"1234"));
    assert_eq!(disk.allocated_bytes(), 512);
}

#[test]
fn read_slices_and_write_from_avoid_intermediate_allocations_and_roll_back_on_error() {
    let mut disk = SparseRamDisk::new(4096);
    assert!(disk.write_from(64, 10, |dst| {
        dst.copy_from_slice(b"0123456789");
        true
    }));
    assert_eq!(disk.allocated_bytes(), 74);

    // Spanning populated prefix + implicit zero tail.
    let (written, zeros) = disk.read_slices(68, 20).expect("spanning slice");
    assert_eq!(written, b"456789");
    assert_eq!(zeros, 14);

    // Pure zero tail beyond allocated prefix.
    let (written, zeros) = disk.read_slices(128, 256).expect("zero tail");
    assert!(written.is_empty());
    assert_eq!(zeros, 256);

    // Out of capacity returns None.
    assert!(disk.read_slices(4090, 16).is_none());

    // Failed write_from rolls back newly extended length.
    assert!(!disk.write_from(500, 64, |_| false));
    assert_eq!(disk.allocated_bytes(), 74);
}
