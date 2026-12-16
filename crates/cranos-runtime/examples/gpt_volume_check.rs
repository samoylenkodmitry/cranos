//! Validate a GPT-partitioned disk image and print verified CRANVOL1 partition IDs and bounds.
use cranos_runtime::block_volume::{
    self, HEADER, Id, has_protective_mbr, parse_gpt_header, verify_gpt_volume_partitions,
};
use std::env;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

fn read_at(f: &mut File, offset: u64, buf: &mut [u8]) -> Result<(), Box<dyn std::error::Error>> {
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        return Err("usage: gpt_volume_check <image> <sector_size>".into());
    }
    let sector_size: usize = args[2].parse()?;
    let mut f = File::open(&args[1])?;
    let total_bytes = f.metadata()?.len();
    if !total_bytes.is_multiple_of(sector_size as u64) {
        return Err("image size not a multiple of sector size".into());
    }
    let total_sectors = total_bytes / sector_size as u64;
    let ss = sector_size as u64;

    let mut mbr = vec![0u8; sector_size];
    read_at(&mut f, 0, &mut mbr)?;
    if !has_protective_mbr(&mbr, total_sectors) {
        return Err("missing protective MBR".into());
    }
    let last_lba = total_sectors - 1;
    let mut pri_sec = vec![0u8; sector_size];
    let mut bak_sec = vec![0u8; sector_size];
    read_at(&mut f, ss, &mut pri_sec)?;
    read_at(&mut f, last_lba * ss, &mut bak_sec)?;
    let pri_hdr = parse_gpt_header(&pri_sec, 1, last_lba, sector_size, total_sectors)
        .ok_or("invalid primary GPT header")?;
    let bak_hdr = parse_gpt_header(&bak_sec, last_lba, 1, sector_size, total_sectors)
        .ok_or("invalid backup GPT header")?;
    let mut pri_entries = vec![0u8; pri_hdr.table_bytes()];
    let mut bak_entries = vec![0u8; bak_hdr.table_bytes()];
    read_at(&mut f, pri_hdr.entries_lba * ss, &mut pri_entries)?;
    read_at(&mut f, bak_hdr.entries_lba * ss, &mut bak_entries)?;
    let parts = verify_gpt_volume_partitions(
        &pri_hdr,
        &bak_hdr,
        &pri_entries,
        &bak_entries,
        sector_size,
        total_sectors,
    )
    .ok_or("GPT table verification failed")?;

    for part in parts {
        let mut header = [0u8; HEADER];
        read_at(&mut f, part.byte_start, &mut header)?;
        let hex: String = header[8..24].iter().map(|b| format!("{b:02x}")).collect();
        let id = Id::parse(&hex).ok_or("invalid CRANVOL1 id")?;
        let cap = block_volume::capacity(id, &header, part.byte_len)
            .ok_or("invalid CRANVOL1 header")?;
        println!("{} {} {} {}", part.part_num, hex, part.byte_start, cap);
    }
    Ok(())
}
