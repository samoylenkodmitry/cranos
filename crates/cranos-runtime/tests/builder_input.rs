use cranos_runtime::{builder::read_image, drive};

#[test]
fn reads_at_most_one_chunk_per_poll_and_preserves_the_tail() {
    const CHUNK: usize = 512 * 1024;
    let len = 2 * CHUNK + 31;
    let mut offsets = Vec::new();
    let mut polls = 0;
    let image = drive(
        read_image(len as u64, len, async |offset, dst| {
            offsets.push(offset as usize);
            dst.fill(offsets.len() as u8);
            Ok(dst.len())
        }),
        || {
            polls += 1;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(offsets, [0, CHUNK, CHUNK * 2]);
    assert_eq!(polls, 3);
    assert_eq!(image.len(), len);
    for (i, bytes) in image.chunks(CHUNK).enumerate() {
        assert!(bytes.iter().all(|&b| b == i as u8 + 1));
    }
}

#[test]
fn cancellation_and_short_reads_never_finish_an_image() {
    let mut reads = 0;
    let result = drive(
        read_image(1 << 20, 1 << 20, async |_, buf| {
            reads += 1;
            Ok(buf.len())
        }),
        || Err(Err("cancelled")),
    );
    assert_eq!(result.unwrap_err(), "cancelled");
    assert_eq!(reads, 1);
    let short = read_image(48, 48, async |_, _| Ok(47));
    assert_eq!(
        drive(short, || panic!()).unwrap_err(),
        "short builder image read"
    );
    let huge = read_image(u64::MAX, 48, async |_, _| panic!());
    assert_eq!(
        drive(huge, || panic!()).unwrap_err(),
        "builder image exceeds size limit"
    );
}
