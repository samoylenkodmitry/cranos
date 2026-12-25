use cranos_runtime::read_blocks::ReadBlocks;

const KIB: u64 = 1024;

#[test]
fn a_second_read_of_the_same_blocks_counts_as_read_again() {
    let mut blocks = ReadBlocks::default();
    assert_eq!(blocks.note(256 * KIB, 128 * 1024), 0);
    assert_eq!(blocks.note(256 * KIB, 128 * 1024), 128 * KIB);
    assert_eq!(blocks.note(0, 128 * 1024), 0, "another place");
}

#[test]
fn only_the_common_part_of_two_reads_counts() {
    let mut blocks = ReadBlocks::default();
    // The end of the first group of 64 blocks lies inside of both reads.
    assert_eq!(blocks.note(240 * KIB, 32 * 1024), 0);
    assert_eq!(blocks.note(256 * KIB, 64 * 1024), 16 * KIB);
    assert_eq!(blocks.note(232 * KIB, 16 * 1024), 8 * KIB);
}

#[test]
fn a_read_of_single_sectors_counts_its_bytes() {
    let mut blocks = ReadBlocks::default();
    assert_eq!(blocks.note(4096 + 512, 512), 0);
    assert_eq!(blocks.note(4096 + 3584, 1024), 512, "one sector of a known block, one of a new block");
    assert_eq!(blocks.note(u64::MAX - 511, 512), 0, "the last place ends the count");
    assert_eq!(blocks.note(0, 0), 0);
}
