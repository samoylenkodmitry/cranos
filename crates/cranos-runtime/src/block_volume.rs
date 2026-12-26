//! A trusted installation selects an opaque block volume by ID. The guest
//! sees sector zero of its filesystem and cannot address the identity header.
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

pub const HEADER: usize = 4096;
const MIB: u64 = 1 << 20;

/// Dedicated GPT partition type GUID for writable `CRANVOL1` guest home volumes:
/// `c2a40501-7c65-4e54-9a43-564f4c554d45` (UEFI mixed-endian on-disk layout).
pub const GPT_VOLUME_TYPE_GUID: [u8; 16] = [
    0x01, 0x05, 0xa4, 0xc2,
    0x65, 0x7c,
    0x54, 0x4e,
    0x9a, 0x43,
    0x56, 0x4f, 0x4c, 0x55, 0x4d, 0x45,
];

/// Maximum GPT partition entry array size accepted by the kernel (128 KiB, e.g. 1024 x 128 B).
pub const GPT_MAX_TABLE_BYTES: usize = 128 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Id([u8; 16]);

impl Id {
    pub fn parse(text: &str) -> Option<Self> {
        if text.len() != 32 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let mut bytes = [0; 16];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16).ok()?;
        }
        (bytes != [0; 16]).then_some(Self(bytes))
    }

    pub fn header(self, len: u64) -> [u8; HEADER] {
        let mut page = [0; HEADER];
        page[..8].copy_from_slice(b"CRANVOL1");
        page[8..24].copy_from_slice(&self.0);
        page[24..32].copy_from_slice(&len.to_le_bytes());
        page
    }

    pub fn to_hex(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(32);
        for b in self.0 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }
}

/// Validates any well-formed `CRANVOL1` header block and returns `(id, capacity_bytes)`.
pub fn parse_header(header: &[u8; HEADER], total: u64) -> Option<(Id, u64)> {
    if &header[..8] != b"CRANVOL1" {
        return None;
    }
    let id_bytes: [u8; 16] = header[8..24].try_into().ok()?;
    if id_bytes == [0; 16] {
        return None;
    }
    let id = Id(id_bytes);
    let len = capacity(id, header, total)?;
    Some((id, len))
}

/// A larger namespace or partition can contain a smaller provisioned volume. Its
/// remaining space is outside the grant, even for a sector-aligned request.
pub fn capacity(id: Id, header: &[u8; HEADER], total: u64) -> Option<u64> {
    let len = u64::from_le_bytes(header[24..32].try_into().ok()?);
    (len.is_multiple_of(MIB)
        && (64 * MIB..=65536 * MIB).contains(&len)
        && len <= total.checked_sub(HEADER as u64)?
        && *header == id.header(len))
        .then_some(len)
}

pub fn translate(capacity: u64, offset: u64, len: usize) -> Option<u64> {
    let end = offset.checked_add(len as u64)?;
    if end > capacity || !offset.is_multiple_of(512) || !len.is_multiple_of(512) {
        return None;
    }
    end.checked_add(HEADER as u64)?;
    offset.checked_add(HEADER as u64)
}

/// Validated byte span of one writable `CRANVOL1` volume on a physical NVMe disk.
///
/// The span covers `[base_byte, base_byte + HEADER + len)`, while guest I/O translation
/// strictly maps `[0, len)` to `[base_byte + HEADER, base_byte + HEADER + len)`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VolumeRange {
    pub disk: usize,
    pub base_byte: u64,
    pub len: u64,
}

impl VolumeRange {
    pub fn new(
        disk: usize,
        base_byte: u64,
        container_len: u64,
        len: u64,
        sector_size: usize,
    ) -> Option<Self> {
        if !matches!(sector_size, 512 | 4096) {
            return None;
        }
        let ss = sector_size as u64;
        if !base_byte.is_multiple_of(HEADER as u64)
            || !base_byte.is_multiple_of(ss)
            || !len.is_multiple_of(MIB)
            || !(64 * MIB..=65536 * MIB).contains(&len)
        {
            return None;
        }
        let required = (HEADER as u64).checked_add(len)?;
        if required > container_len {
            return None;
        }
        base_byte.checked_add(required)?;
        Some(Self {
            disk,
            base_byte,
            len,
        })
    }

    pub fn end_byte(&self) -> Option<u64> {
        self.base_byte
            .checked_add(HEADER as u64)?
            .checked_add(self.len)
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        if self.disk != other.disk {
            return false;
        }
        let (Some(a_end), Some(b_end)) = (self.end_byte(), other.end_byte()) else {
            return true;
        };
        self.base_byte < b_end && other.base_byte < a_end
    }

    pub fn translate(&self, offset: u64, len: usize) -> Option<u64> {
        let rel = translate(self.len, offset, len)?;
        let phys = self.base_byte.checked_add(rel)?;
        let phys_end = phys.checked_add(len as u64)?;
        (phys_end <= self.end_byte()?).then_some(phys)
    }
}

/// One verified contiguous physical extent of a file-backed `CRANVOL1` home volume.
/// Both `log_start`, `phys_start`, and `len` are strictly 4 KiB-aligned.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PhysicalExtent {
    pub log_start: u64,
    pub phys_start: u64,
    pub len: u64,
}

/// Verified non-sparse, non-overlapping extent map backing a file-stored `CRANVOL1` volume
/// (e.g. `vol0:/cranos/homes/chrome.img`) directly via raw NVMe block I/O without mutating
/// host ext4 filesystem metadata.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ExtentMap {
    pub disk: usize,
    pub len: u64,
    extents: Vec<PhysicalExtent>,
}

impl ExtentMap {
    /// Validates a file-backed `CRANVOL1` header and its full extent coverage of `[0, HEADER + len)`.
    /// Fails closed on sparse holes, truncation, unaligned offsets, overflow, or physical overlap.
    pub fn new(
        disk: usize,
        header: &[u8; HEADER],
        file_size: u64,
        sector_size: usize,
        raw_extents: &[PhysicalExtent],
    ) -> Option<(Id, Self)> {
        if !matches!(sector_size, 512 | 4096) {
            return None;
        }
        let ss = sector_size as u64;
        let (id, len) = parse_header(header, file_size)?;
        let required = (HEADER as u64).checked_add(len)?;
        if required > file_size || raw_extents.is_empty() {
            return None;
        }
        let mut extents: Vec<PhysicalExtent> = Vec::with_capacity(raw_extents.len());
        let mut cursor = 0u64;
        for &ext in raw_extents {
            if cursor >= required {
                break;
            }
            if ext.len == 0
                || ext.log_start != cursor
                || !ext.log_start.is_multiple_of(HEADER as u64)
                || !ext.len.is_multiple_of(HEADER as u64)
                || !ext.phys_start.is_multiple_of(HEADER as u64)
                || !ext.phys_start.is_multiple_of(ss)
            {
                return None;
            }
            let take = ext.len.min(required - cursor);
            if !take.is_multiple_of(HEADER as u64) {
                return None;
            }
            ext.phys_start.checked_add(take)?;
            cursor = cursor.checked_add(take)?;
            if let Some(prev) = extents.last_mut()
                && prev.phys_start.checked_add(prev.len) == Some(ext.phys_start)
            {
                prev.len = prev.len.checked_add(take)?;
            } else {
                extents.push(PhysicalExtent {
                    log_start: ext.log_start,
                    phys_start: ext.phys_start,
                    len: take,
                });
            }
        }
        if cursor != required {
            return None;
        }
        // Reject any physical block aliasing inside the extent list.
        let mut phys_spans: Vec<(u64, u64)> = extents
            .iter()
            .map(|e| (e.phys_start, e.phys_start + e.len))
            .collect();
        phys_spans.sort_unstable_by_key(|&(start, _)| start);
        for pair in phys_spans.windows(2) {
            if pair[0].1 > pair[1].0 {
                return None;
            }
        }
        Some((id, Self { disk, len, extents }))
    }

    pub fn extents(&self) -> &[PhysicalExtent] {
        &self.extents
    }

    /// Translates guest byte range `[offset, offset + len)` (sector-aligned within `[0, self.len)`)
    /// into one or more `(phys_byte_start, chunk_len)` slices inside verified physical extents.
    pub fn translate_slices(&self, offset: u64, len: usize) -> Option<Vec<(u64, usize)>> {
        let mut rel = translate(self.len, offset, len)?;
        if len == 0 {
            return Some(Vec::new());
        }
        let mut rem = len;
        let mut out = Vec::with_capacity(2);
        let mut idx = match self
            .extents
            .binary_search_by_key(&rel, |e| e.log_start)
        {
            Ok(i) => i,
            Err(i) => i.checked_sub(1)?,
        };
        while rem > 0 {
            let ext = *self.extents.get(idx)?;
            let ext_end = ext.log_start.checked_add(ext.len)?;
            if rel < ext.log_start || rel >= ext_end {
                return None;
            }
            let inner = rel - ext.log_start;
            let take = ((ext_end - rel) as usize).min(rem);
            let phys = ext.phys_start.checked_add(inner)?;
            out.push((phys, take));
            rel = rel.checked_add(take as u64)?;
            rem -= take;
            idx += 1;
        }
        Some(out)
    }

    pub fn overlaps_range(&self, other: &VolumeRange) -> bool {
        if self.disk != other.disk {
            return false;
        }
        let Some(o_end) = other.end_byte() else {
            return true;
        };
        self.extents.iter().any(|e| {
            let Some(e_end) = e.phys_start.checked_add(e.len) else {
                return true;
            };
            e.phys_start < o_end && other.base_byte < e_end
        })
    }

    pub fn overlaps_extents(&self, other: &Self) -> bool {
        if self.disk != other.disk {
            return false;
        }
        for a in &self.extents {
            let Some(a_end) = a.phys_start.checked_add(a.len) else {
                return true;
            };
            for b in &other.extents {
                let Some(b_end) = b.phys_start.checked_add(b.len) else {
                    return true;
                };
                if a.phys_start < b_end && b.phys_start < a_end {
                    return true;
                }
            }
        }
        false
    }
}

/// Physical storage backing one verified `CRANVOL1` writable guest home volume.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum VolumeBacking {
    Range(VolumeRange),
    Extents(ExtentMap),
}

impl VolumeBacking {
    pub fn len(&self) -> u64 {
        match self {
            Self::Range(r) => r.len,
            Self::Extents(e) => e.len,
        }
    }

    pub fn disk(&self) -> usize {
        match self {
            Self::Range(r) => r.disk,
            Self::Extents(e) => e.disk,
        }
    }

    pub fn is_valid(&self) -> bool {
        match self {
            Self::Range(r) => r.end_byte().is_some(),
            Self::Extents(e) => !e.extents.is_empty(),
        }
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Range(a), Self::Range(b)) => a.overlaps(b),
            (Self::Extents(a), Self::Range(b)) => a.overlaps_range(b),
            (Self::Range(a), Self::Extents(b)) => b.overlaps_range(a),
            (Self::Extents(a), Self::Extents(b)) => a.overlaps_extents(b),
        }
    }
}

/// Active exclusive writer reservations across all disks, partitions, and extent-mapped homes.
#[derive(Default, Debug)]
pub struct Reservations {
    active: Vec<VolumeBacking>,
}

impl Reservations {
    pub const fn new() -> Self {
        Self { active: Vec::new() }
    }

    pub fn acquire(&mut self, range: VolumeRange) -> Result<(), &'static str> {
        self.acquire_backing(VolumeBacking::Range(range))
    }

    pub fn release(&mut self, range: VolumeRange) {
        self.release_backing(&VolumeBacking::Range(range));
    }

    pub fn acquire_backing(&mut self, backing: VolumeBacking) -> Result<(), &'static str> {
        if !backing.is_valid() {
            return Err("invalid Linux home range");
        }
        if self.active.iter().any(|existing| existing.overlaps(&backing)) {
            return Err("Linux home already in use");
        }
        self.active.push(backing);
        Ok(())
    }

    pub fn release_backing(&mut self, backing: &VolumeBacking) {
        if let Some(pos) = self.active.iter().position(|existing| existing == backing) {
            self.active.swap_remove(pos);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GptHeader {
    pub my_lba: u64,
    pub alternate_lba: u64,
    pub first_usable_lba: u64,
    pub last_usable_lba: u64,
    pub disk_guid: [u8; 16],
    pub entries_lba: u64,
    pub num_entries: usize,
    pub entry_size: usize,
    pub entries_crc32: u32,
}

impl GptHeader {
    pub fn table_bytes(&self) -> usize {
        self.num_entries * self.entry_size
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GptPartition {
    pub part_num: usize,
    pub byte_start: u64,
    pub byte_len: u64,
}

fn le32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn le64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

const CRC32_SLICE8: [[u32; 256]; 8] = make_crc32_tables();

const fn make_crc32_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (c & 1).wrapping_neg();
            c = (c >> 1) ^ (0xEDB8_8320u32 & mask);
            bit += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut k = 1usize;
    while k < 8 {
        let mut idx = 0usize;
        while idx < 256 {
            let prev = tables[k - 1][idx];
            tables[k][idx] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            idx += 1;
        }
        k += 1;
    }
    tables
}

/// Incrementally updates a finalized IEEE 802.3 CRC32 checksum across `data` using
/// pure-safe Slicing-by-8 lookup tables (`0` allocations).
pub fn crc32_ieee_update(prev_crc: u32, data: &[u8]) -> u32 {
    let mut crc = !prev_crc;
    let t = &CRC32_SLICE8;
    let (chunks, tail) = data.as_chunks::<8>();
    for chunk in chunks {
        let lo = crc ^ u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        crc = t[7][(lo & 0xFF) as usize]
            ^ t[6][((lo >> 8) & 0xFF) as usize]
            ^ t[5][((lo >> 16) & 0xFF) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][chunk[4] as usize]
            ^ t[2][chunk[5] as usize]
            ^ t[1][chunk[6] as usize]
            ^ t[0][chunk[7] as usize];
    }
    for &b in tail {
        crc = (crc >> 8) ^ t[0][((crc ^ u32::from(b)) & 0xFF) as usize];
    }
    !crc
}

/// Computes the IEEE 802.3 CRC32 checksum of `data` using pure-safe Slicing-by-8 tables.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    crc32_ieee_update(0, data)
}

fn header_crc32(sector: &[u8], header_size: usize) -> u32 {
    let crc = crc32_ieee_update(0, &sector[..16]);
    let crc = crc32_ieee_update(crc, &[0u8; 4]);
    crc32_ieee_update(crc, &sector[20..header_size])
}

/// Checks for a strict UEFI protective MBR at LBA 0: exactly one non-empty
/// partition record of type `0xEE` starting at LBA 1 and spanning
/// `min(total_sectors - 1, u32::MAX)` sectors, with no hybrid entries.
pub fn has_protective_mbr(mbr: &[u8], total_sectors: u64) -> bool {
    if mbr.len() < 512 || total_sectors < 2 || mbr[510] != 0x55 || mbr[511] != 0xAA {
        return false;
    }
    let expected_sectors = (total_sectors - 1).min(u32::MAX as u64) as u32;
    let mut protective_count = 0usize;
    for slot in 0..4 {
        let off = 446 + slot * 16;
        let entry = &mbr[off..off + 16];
        if entry.iter().all(|&b| b == 0) {
            continue;
        }
        let ptype = entry[4];
        let first_lba = le32(mbr, off + 8);
        let sectors = le32(mbr, off + 12);
        if ptype != 0xEE || first_lba != 1 || sectors != expected_sectors {
            return false;
        }
        protective_count += 1;
    }
    protective_count == 1
}

/// Parses and validates a single UEFI GPT header (primary at LBA 1 or backup at `total_sectors - 1`).
pub fn parse_gpt_header(
    sector: &[u8],
    expected_lba: u64,
    expected_alt_lba: u64,
    sector_size: usize,
    total_sectors: u64,
) -> Option<GptHeader> {
    if !matches!(sector_size, 512 | 4096) || sector.len() < sector_size || total_sectors < 6 {
        return None;
    }
    let last_lba = total_sectors - 1;
    let is_primary = expected_lba == 1 && expected_alt_lba == last_lba;
    let is_backup = expected_lba == last_lba && expected_alt_lba == 1;
    if !is_primary && !is_backup {
        return None;
    }
    if &sector[0..8] != b"EFI PART" || le32(sector, 8) != 0x0001_0000 {
        return None;
    }
    let header_size = le32(sector, 12) as usize;
    if !(92..=sector_size).contains(&header_size)
        || le32(sector, 20) != 0
        || !sector[92..header_size].iter().all(|&b| b == 0)
    {
        return None;
    }
    let stored_crc = le32(sector, 16);
    if header_crc32(sector, header_size) != stored_crc {
        return None;
    }
    let my_lba = le64(sector, 24);
    let alternate_lba = le64(sector, 32);
    let first_usable_lba = le64(sector, 40);
    let last_usable_lba = le64(sector, 48);
    let mut disk_guid = [0u8; 16];
    disk_guid.copy_from_slice(&sector[56..72]);
    let entries_lba = le64(sector, 72);
    let num_entries = le32(sector, 80) as usize;
    let entry_size = le32(sector, 84) as usize;
    let entries_crc32 = le32(sector, 88);

    if my_lba != expected_lba || alternate_lba != expected_alt_lba || disk_guid == [0; 16] {
        return None;
    }
    if num_entries == 0
        || !(128..=512).contains(&entry_size)
        || !entry_size.is_power_of_two()
    {
        return None;
    }
    let table_bytes = num_entries.checked_mul(entry_size)?;
    if table_bytes > GPT_MAX_TABLE_BYTES {
        return None;
    }
    let table_sectors = table_bytes.div_ceil(sector_size) as u64;
    let entries_end = entries_lba.checked_add(table_sectors)?;
    if first_usable_lba > last_usable_lba || last_usable_lba >= last_lba {
        return None;
    }
    if is_primary {
        if entries_lba < 2 || entries_end > first_usable_lba {
            return None;
        }
    } else if entries_lba <= last_usable_lba || entries_end > last_lba {
        return None;
    }

    Some(GptHeader {
        my_lba,
        alternate_lba,
        first_usable_lba,
        last_usable_lba,
        disk_guid,
        entries_lba,
        num_entries,
        entry_size,
        entries_crc32,
    })
}

/// Verifies primary/backup GPT agreement, full-table CRC32, partition bounds, and pairwise
/// non-overlap across all entries, then returns aligned `GPT_VOLUME_TYPE_GUID` partitions.
pub fn verify_gpt_volume_partitions(
    primary_hdr: &GptHeader,
    backup_hdr: &GptHeader,
    primary_entries: &[u8],
    backup_entries: &[u8],
    sector_size: usize,
    total_sectors: u64,
) -> Option<Vec<GptPartition>> {
    if !matches!(sector_size, 512 | 4096) || total_sectors < 6 {
        return None;
    }
    let last_lba = total_sectors - 1;
    if primary_hdr.my_lba != 1
        || primary_hdr.alternate_lba != last_lba
        || backup_hdr.my_lba != last_lba
        || backup_hdr.alternate_lba != 1
        || primary_hdr.disk_guid != backup_hdr.disk_guid
        || primary_hdr.first_usable_lba != backup_hdr.first_usable_lba
        || primary_hdr.last_usable_lba != backup_hdr.last_usable_lba
        || primary_hdr.num_entries != backup_hdr.num_entries
        || primary_hdr.entry_size != backup_hdr.entry_size
        || primary_hdr.entries_crc32 != backup_hdr.entries_crc32
    {
        return None;
    }
    let table_bytes = primary_hdr.table_bytes();
    if primary_entries.len() != table_bytes
        || backup_entries.len() != table_bytes
        || primary_entries != backup_entries
        || crc32_ieee(primary_entries) != primary_hdr.entries_crc32
    {
        return None;
    }

    let ss = sector_size as u64;
    let disk_bytes = total_sectors.checked_mul(ss)?;
    let mut all_ranges: Vec<(u64, u64)> = Vec::new();
    let mut volumes: Vec<GptPartition> = Vec::new();

    for idx in 0..primary_hdr.num_entries {
        let off = idx * primary_hdr.entry_size;
        let ent = &primary_entries[off..off + primary_hdr.entry_size];
        let type_guid = &ent[0..16];
        let first_lba = le64(ent, 32);
        let last_lba_ent = le64(ent, 40);
        if type_guid.iter().all(|&b| b == 0) {
            if first_lba != 0 || last_lba_ent != 0 {
                return None;
            }
            continue;
        }
        if first_lba < primary_hdr.first_usable_lba
            || last_lba_ent > primary_hdr.last_usable_lba
            || first_lba > last_lba_ent
        {
            return None;
        }
        let byte_start = first_lba.checked_mul(ss)?;
        let sectors = last_lba_ent.checked_sub(first_lba)?.checked_add(1)?;
        let byte_len = sectors.checked_mul(ss)?;
        let byte_end = byte_start.checked_add(byte_len)?;
        if byte_end > disk_bytes {
            return None;
        }
        all_ranges.push((byte_start, byte_end));
        if type_guid == GPT_VOLUME_TYPE_GUID
            && byte_start.is_multiple_of(HEADER as u64)
            && byte_start.is_multiple_of(ss)
            && byte_len.is_multiple_of(ss)
            && byte_len >= (HEADER as u64) + 64 * MIB
        {
            volumes.push(GptPartition {
                part_num: idx + 1,
                byte_start,
                byte_len,
            });
        }
    }

    all_ranges.sort_unstable_by_key(|&(start, _)| start);
    for pair in all_ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return None;
        }
    }

    Some(volumes)
}

/// Metadata for one discovered verified `CRANVOL1` home volume on an NVMe disk.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DiscoveredVolume {
    pub id: Id,
    pub range: VolumeRange,
    /// `None` for a raw whole-namespace volume; `Some(1..)` for a verified GPT partition.
    pub gpt_part: Option<usize>,
    /// `true` when another discovered volume on any disk carries the same `Id`.
    pub duplicate: bool,
}

fn scan_disk_volumes<F>(
    disk: usize,
    sector_size: usize,
    total_sectors: u64,
    read_bytes: &mut F,
    out: &mut Vec<DiscoveredVolume>,
) -> Result<(), &'static str>
where
    F: FnMut(usize, u64, &mut [u8]) -> Result<(), &'static str>,
{
    if !matches!(sector_size, 512 | 4096) {
        return Ok(());
    }
    let Some(bytes) = total_sectors.checked_mul(sector_size as u64) else {
        return Ok(());
    };
    if bytes < HEADER as u64 {
        return Ok(());
    }
    let mut header = [0u8; HEADER];
    read_bytes(disk, 0, &mut header)?;
    if let Some((id, len)) = parse_header(&header, bytes)
        && let Some(range) = VolumeRange::new(disk, 0, bytes, len, sector_size)
    {
        out.push(DiscoveredVolume {
            id,
            range,
            gpt_part: None,
            duplicate: false,
        });
    }
    if total_sectors < 6 || !has_protective_mbr(&header[..sector_size], total_sectors) {
        return Ok(());
    }
    let ss = sector_size as u64;
    let last_lba = total_sectors - 1;
    let mut pri_sec = vec![0u8; sector_size];
    let mut bak_sec = vec![0u8; sector_size];
    read_bytes(disk, ss, &mut pri_sec)?;
    read_bytes(disk, last_lba.saturating_mul(ss), &mut bak_sec)?;
    let Some(pri_hdr) = parse_gpt_header(&pri_sec, 1, last_lba, sector_size, total_sectors) else {
        return Ok(());
    };
    let Some(bak_hdr) = parse_gpt_header(&bak_sec, last_lba, 1, sector_size, total_sectors) else {
        return Ok(());
    };
    let table_bytes = pri_hdr.table_bytes();
    if bak_hdr.table_bytes() != table_bytes {
        return Ok(());
    }
    let mut pri_entries = vec![0u8; table_bytes];
    let mut bak_entries = vec![0u8; table_bytes];
    read_bytes(disk, pri_hdr.entries_lba.saturating_mul(ss), &mut pri_entries)?;
    read_bytes(disk, bak_hdr.entries_lba.saturating_mul(ss), &mut bak_entries)?;
    let Some(parts) = verify_gpt_volume_partitions(
        &pri_hdr,
        &bak_hdr,
        &pri_entries,
        &bak_entries,
        sector_size,
        total_sectors,
    ) else {
        return Ok(());
    };
    for part in parts {
        let mut part_hdr = [0u8; HEADER];
        read_bytes(disk, part.byte_start, &mut part_hdr)?;
        let Some((id, len)) = parse_header(&part_hdr, part.byte_len) else {
            continue;
        };
        let Some(range) =
            VolumeRange::new(disk, part.byte_start, part.byte_len, len, sector_size)
        else {
            continue;
        };
        out.push(DiscoveredVolume {
            id,
            range,
            gpt_part: Some(part.part_num),
            duplicate: false,
        });
    }
    Ok(())
}

/// Lists every verified raw or GPT `CRANVOL1` home volume across all readable disks.
///
/// Unreadable disks are skipped for display purposes; duplicate IDs across disks/partitions
/// are marked with `duplicate = true` so management UIs can flag conflicts.
pub fn discover_all_volumes<F>(disks: &[(usize, u64)], mut read_bytes: F) -> Vec<DiscoveredVolume>
where
    F: FnMut(usize, u64, &mut [u8]) -> Result<(), &'static str>,
{
    let mut found = Vec::new();
    for (disk, &(sector_size, total_sectors)) in disks.iter().enumerate() {
        let before = found.len();
        if scan_disk_volumes(disk, sector_size, total_sectors, &mut read_bytes, &mut found).is_err()
        {
            found.truncate(before);
        }
    }
    for i in 0..found.len() {
        for j in (i + 1)..found.len() {
            if found[i].id == found[j].id {
                found[i].duplicate = true;
                found[j].duplicate = true;
            }
        }
    }
    found
}

/// Scans all raw namespaces and verified primary+backup GPT `GPT_VOLUME_TYPE_GUID` partitions
/// across all NVMe disks, returning the unique `VolumeRange` matching `id` or failing closed on
/// missing/ambiguous/duplicate volumes or I/O errors inside candidate disks/partitions.
pub fn discover_unique_volume<F>(
    id: Id,
    disks: &[(usize, u64)],
    mut read_bytes: F,
) -> Result<VolumeRange, &'static str>
where
    F: FnMut(usize, u64, &mut [u8]) -> Result<(), &'static str>,
{
    let mut found = Vec::new();
    for (disk, &(sector_size, total_sectors)) in disks.iter().enumerate() {
        scan_disk_volumes(disk, sector_size, total_sectors, &mut read_bytes, &mut found)?;
    }
    let mut selected: Option<VolumeRange> = None;
    for vol in found {
        if vol.id == id && selected.replace(vol.range).is_some() {
            return Err("duplicate Linux home volume");
        }
    }
    selected.ok_or("Linux home volume unavailable")
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINUX_FS_GUID: [u8; 16] = [
        0xaf, 0x3d, 0xc6, 0x0f, 0x83, 0x84, 0x72, 0x47,
        0x8e, 0x79, 0x3d, 0x69, 0xd8, 0x47, 0x7d, 0xe4,
    ];

    fn build_gpt_fixture(
        sector_size: usize,
        total_sectors: u64,
        parts: &[([u8; 16], u64, u64)],
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let num_entries = 128usize;
        let entry_size = 128usize;
        let table_bytes = num_entries * entry_size;
        let table_sectors = table_bytes.div_ceil(sector_size) as u64;
        let first_usable = 2 + table_sectors;
        let last_usable = total_sectors - 1 - table_sectors - 1;
        let disk_guid = [0x42u8; 16];

        let mut mbr = vec![0u8; sector_size];
        mbr[446 + 4] = 0xEE;
        mbr[446 + 8..446 + 12].copy_from_slice(&1u32.to_le_bytes());
        let mbr_secs = (total_sectors - 1).min(u32::MAX as u64) as u32;
        mbr[446 + 12..446 + 16].copy_from_slice(&mbr_secs.to_le_bytes());
        mbr[510] = 0x55;
        mbr[511] = 0xAA;

        let mut entries = vec![0u8; table_bytes];
        for (i, &(type_guid, first_lba, last_lba)) in parts.iter().enumerate() {
            let off = i * entry_size;
            entries[off..off + 16].copy_from_slice(&type_guid);
            entries[off + 16..off + 32].copy_from_slice(&[(i + 1) as u8; 16]);
            entries[off + 32..off + 40].copy_from_slice(&first_lba.to_le_bytes());
            entries[off + 40..off + 48].copy_from_slice(&last_lba.to_le_bytes());
        }
        let entries_crc = crc32_ieee(&entries);

        let make_hdr = |my_lba: u64, alt_lba: u64, ent_lba: u64| -> Vec<u8> {
            let mut h = vec![0u8; sector_size];
            h[0..8].copy_from_slice(b"EFI PART");
            h[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
            h[12..16].copy_from_slice(&92u32.to_le_bytes());
            h[24..32].copy_from_slice(&my_lba.to_le_bytes());
            h[32..40].copy_from_slice(&alt_lba.to_le_bytes());
            h[40..48].copy_from_slice(&first_usable.to_le_bytes());
            h[48..56].copy_from_slice(&last_usable.to_le_bytes());
            h[56..72].copy_from_slice(&disk_guid);
            h[72..80].copy_from_slice(&ent_lba.to_le_bytes());
            h[80..84].copy_from_slice(&(num_entries as u32).to_le_bytes());
            h[84..88].copy_from_slice(&(entry_size as u32).to_le_bytes());
            h[88..92].copy_from_slice(&entries_crc.to_le_bytes());
            let crc = header_crc32(&h, 92);
            h[16..20].copy_from_slice(&crc.to_le_bytes());
            h
        };

        let pri_hdr = make_hdr(1, total_sectors - 1, 2);
        let bak_hdr = make_hdr(total_sectors - 1, 1, total_sectors - 1 - table_sectors);
        (mbr, pri_hdr, entries.clone(), bak_hdr, entries)
    }

    #[test]
    fn only_a_provisioned_disk_matches() {
        let id = Id::parse("00112233445566778899aabbccddeeff").unwrap();
        let header = id.header(64 * MIB);
        assert_eq!(capacity(id, &header, 64 * MIB + 4096), Some(64 * MIB));
        assert_eq!(capacity(id, &header, 1_000_000_000_000), Some(64 * MIB));
        assert_eq!(capacity(id, &header, 64 * MIB), None);
        assert_eq!(capacity(id, &header, 512), None);
        for len in [0, 63 * MIB, 64 * MIB + 512, 65537 * MIB, u64::MAX] {
            assert_eq!(capacity(id, &id.header(len), u64::MAX), None);
        }
        let mut other = header;
        other[12] ^= 1;
        assert_eq!(capacity(id, &other, 128 * MIB), None);
        other = header;
        other[32] = 1;
        assert_eq!(capacity(id, &other, 128 * MIB), None);
        assert_ne!(id.header(MIB), id.header(2 * MIB));
        assert_eq!(id.header(64 * MIB)[8..11], [0, 17, 34]);
        assert!(Id::parse("00000000000000000000000000000000").is_none());
        assert!(Id::parse("00112233445566778899aabbccddeezz").is_none());
    }

    #[test]
    fn first_last_unaligned_and_wrapped_requests() {
        assert_eq!(translate(MIB, 0, 512), Some(4096));
        assert_eq!(translate(MIB, MIB - 512, 512), Some(MIB + 3584));
        assert_eq!(translate(MIB, MIB, 512), None);
        assert_eq!(translate(MIB, 3, 512), None);
        assert_eq!(translate(MIB, 0, 42), None);
        assert_eq!(translate(u64::MAX, u64::MAX - 511, 512), None);
    }

    #[test]
    fn gpt_accepts_aligned_cranvol_partitions_on_512_and_4096_sector_disks() {
        for ss in [512usize, 4096usize] {
            let spm = (MIB / ss as u64) as u64; // sectors per MiB
            let total_sectors = 256 * spm;
            let p1_start = 1 * spm;
            let p1_end = p1_start + 16 * spm - 1; // Linux neighbor
            let p2_start = 20 * spm;
            let p2_end = p2_start + 65 * spm - 1; // CranOS vol A
            let p3_start = 90 * spm;
            let p3_end = p3_start + 65 * spm - 1; // CranOS vol B
            let (mbr, pri_h, pri_e, bak_h, bak_e) = build_gpt_fixture(
                ss,
                total_sectors,
                &[
                    (LINUX_FS_GUID, p1_start, p1_end),
                    (GPT_VOLUME_TYPE_GUID, p2_start, p2_end),
                    (GPT_VOLUME_TYPE_GUID, p3_start, p3_end),
                ],
            );
            assert!(has_protective_mbr(&mbr, total_sectors));
            // Hybrid MBR (extra 0x83 entry) and truncated 0xEE entry (size 1) must be rejected.
            let mut hybrid_mbr = mbr.clone();
            hybrid_mbr[446 + 16 + 4] = 0x83;
            hybrid_mbr[446 + 16 + 8..446 + 16 + 12].copy_from_slice(&2048u32.to_le_bytes());
            hybrid_mbr[446 + 16 + 12..446 + 16 + 16].copy_from_slice(&4096u32.to_le_bytes());
            assert!(!has_protective_mbr(&hybrid_mbr, total_sectors));
            let mut short_mbr = mbr.clone();
            short_mbr[446 + 12..446 + 16].copy_from_slice(&1u32.to_le_bytes());
            assert!(!has_protective_mbr(&short_mbr, total_sectors));
            let ph = parse_gpt_header(&pri_h, 1, total_sectors - 1, ss, total_sectors).unwrap();
            let bh = parse_gpt_header(&bak_h, total_sectors - 1, 1, ss, total_sectors).unwrap();
            let vols = verify_gpt_volume_partitions(&ph, &bh, &pri_e, &bak_e, ss, total_sectors)
                .unwrap();
            assert_eq!(
                vols,
                vec![
                    GptPartition {
                        part_num: 2,
                        byte_start: p2_start * ss as u64,
                        byte_len: 65 * MIB,
                    },
                    GptPartition {
                        part_num: 3,
                        byte_start: p3_start * ss as u64,
                        byte_len: 65 * MIB,
                    },
                ]
            );
        }
    }

    #[test]
    fn gpt_rejects_backup_mismatch_bad_crc_overlap_table_collision_and_unaligned_volume() {
        let ss = 512usize;
        let spm = (MIB / ss as u64) as u64;
        let total_sectors = 256 * spm;
        let p1 = (LINUX_FS_GUID, 1 * spm, 16 * spm - 1);
        let p2 = (GPT_VOLUME_TYPE_GUID, 20 * spm, 85 * spm - 1);
        let (_, pri_h, pri_e, bak_h, bak_e) =
            build_gpt_fixture(ss, total_sectors, &[p1, p2]);
        let ph = parse_gpt_header(&pri_h, 1, total_sectors - 1, ss, total_sectors).unwrap();
        let bh = parse_gpt_header(&bak_h, total_sectors - 1, 1, ss, total_sectors).unwrap();

        // Corrupt primary header CRC.
        let mut bad_h = pri_h.clone();
        bad_h[56] ^= 1;
        assert!(parse_gpt_header(&bad_h, 1, total_sectors - 1, ss, total_sectors).is_none());

        // Primary vs backup table byte disagreement.
        let mut bad_bak_e = bak_e.clone();
        bad_bak_e[128 * 3] ^= 1;
        assert!(
            verify_gpt_volume_partitions(&ph, &bh, &pri_e, &bad_bak_e, ss, total_sectors).is_none()
        );

        // Primary vs backup header disagreement (different disk_guid with valid CRCs).
        let mut diff_bh = bh;
        diff_bh.disk_guid[0] ^= 1;
        assert!(
            verify_gpt_volume_partitions(&ph, &diff_bh, &pri_e, &bak_e, ss, total_sectors)
                .is_none()
        );

        // Overlapping partitions (even involving a non-CranOS neighbor) invalidate the whole table.
        let (_, ov_ph, ov_pe, ov_bh, ov_be) = build_gpt_fixture(
            ss,
            total_sectors,
            &[
                (LINUX_FS_GUID, 1 * spm, 25 * spm),
                (GPT_VOLUME_TYPE_GUID, 20 * spm, 85 * spm - 1),
            ],
        );
        let oph = parse_gpt_header(&ov_ph, 1, total_sectors - 1, ss, total_sectors).unwrap();
        let obh = parse_gpt_header(&ov_bh, total_sectors - 1, 1, ss, total_sectors).unwrap();
        assert!(
            verify_gpt_volume_partitions(&oph, &obh, &ov_pe, &ov_be, ss, total_sectors).is_none()
        );

        // Partition overlapping primary GPT table (< first_usable_lba) is rejected.
        let (_, tbl_ph, tbl_pe, tbl_bh, tbl_be) = build_gpt_fixture(
            ss,
            total_sectors,
            &[(GPT_VOLUME_TYPE_GUID, 10, 65 * spm)],
        );
        let tph = parse_gpt_header(&tbl_ph, 1, total_sectors - 1, ss, total_sectors).unwrap();
        let tbh = parse_gpt_header(&tbl_bh, total_sectors - 1, 1, ss, total_sectors).unwrap();
        assert!(
            verify_gpt_volume_partitions(&tph, &tbh, &tbl_pe, &tbl_be, ss, total_sectors).is_none()
        );

        // Unaligned 512-byte start (not 4096-byte aligned) is excluded from writable volumes.
        let (_, ua_ph, ua_pe, ua_bh, ua_be) = build_gpt_fixture(
            ss,
            total_sectors,
            &[(GPT_VOLUME_TYPE_GUID, 20 * spm + 1, 86 * spm)],
        );
        let uph = parse_gpt_header(&ua_ph, 1, total_sectors - 1, ss, total_sectors).unwrap();
        let ubh = parse_gpt_header(&ua_bh, total_sectors - 1, 1, ss, total_sectors).unwrap();
        assert!(
            verify_gpt_volume_partitions(&uph, &ubh, &ua_pe, &ua_be, ss, total_sectors)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn reservations_allow_two_partitions_on_one_disk_and_release_after_drop() {
        let mut res = Reservations::new();
        let part_a = VolumeRange::new(0, 20 * MIB, 65 * MIB, 64 * MIB, 512).unwrap();
        let part_b = VolumeRange::new(0, 90 * MIB, 65 * MIB, 64 * MIB, 512).unwrap();
        let overlap = VolumeRange::new(0, 80 * MIB, 65 * MIB, 64 * MIB, 512).unwrap();

        // Translations strictly protect the 4096-byte header page and end boundary.
        assert_eq!(part_a.translate(0, 512), Some(20 * MIB + 4096));
        assert_eq!(
            part_a.translate(64 * MIB - 512, 512),
            Some(20 * MIB + 4096 + 64 * MIB - 512)
        );
        assert_eq!(part_a.translate(64 * MIB, 512), None);
        assert_eq!(part_a.translate(1, 512), None);

        // Two distinct partitions on disk 0 open concurrently.
        assert!(res.acquire(part_a).is_ok());
        assert!(res.acquire(part_b).is_ok());
        // Duplicate and overlapping opens fail closed without corrupting state.
        assert!(res.acquire(part_a).is_err());
        assert!(res.acquire(overlap).is_err());
        // Release frees only the released span; re-acquiring succeeds.
        res.release(part_a);
        assert!(res.acquire(part_b).is_err());
        assert!(res.acquire(part_a).is_ok());
    }

    #[test]
    fn discover_unique_volume_checks_duplicates_across_raw_and_gpt_and_isolates_writers() {
        let ss = 512usize;
        let spm = MIB / ss as u64;
        // Build a compact virtual multi-disk shim backed by sparse sector maps so we don't allocate 256 MiB.
        let total_sectors = 256 * spm;
        let p_neighbor = (LINUX_FS_GUID, 1 * spm, 16 * spm - 1);
        let p_a = (GPT_VOLUME_TYPE_GUID, 20 * spm, 85 * spm - 1);
        let p_b = (GPT_VOLUME_TYPE_GUID, 90 * spm, 155 * spm - 1);
        let (mbr, pri_h, pri_e, bak_h, bak_e) =
            build_gpt_fixture(ss, total_sectors, &[p_neighbor, p_a, p_b]);
        let id_a = Id::parse("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa").unwrap();
        let id_b = Id::parse("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb").unwrap();
        let id_c = Id::parse("cccccccccccccccccccccccccccccccc").unwrap();
        let hdr_a = id_a.header(64 * MIB);
        let hdr_b = id_b.header(64 * MIB);
        let hdr_c = id_c.header(64 * MIB);
        let bak_ent_off = (total_sectors - 1 - (pri_e.len() / ss) as u64) * ss as u64;
        let bak_hdr_off = (total_sectors - 1) * ss as u64;

        let read_gpt_disk = |off: u64, dst: &mut [u8], hdr_p2: &[u8; HEADER], hdr_p3: &[u8; HEADER]| {
            dst.fill(0);
            let chunks: &[(u64, &[u8])] = &[
                (0, &mbr),
                (ss as u64, &pri_h),
                ((2 * ss) as u64, &pri_e),
                (p_a.1 * ss as u64, hdr_p2),
                (p_b.1 * ss as u64, hdr_p3),
                (bak_ent_off, &bak_e),
                (bak_hdr_off, &bak_h),
            ];
            let end = off + dst.len() as u64;
            for &(c_off, c_bytes) in chunks {
                let c_end = c_off + c_bytes.len() as u64;
                let ov_s = off.max(c_off);
                let ov_e = end.min(c_end);
                if ov_s < ov_e {
                    let src_s = (ov_s - c_off) as usize;
                    let dst_s = (ov_s - off) as usize;
                    let n = (ov_e - ov_s) as usize;
                    dst[dst_s..dst_s + n].copy_from_slice(&c_bytes[src_s..src_s + n]);
                }
            }
            Ok(())
        };

        // 1. Disk 0 has two GPT volumes (A and B); Disk 1 has raw volume C. All three discover uniquely.
        let disks = [(ss, total_sectors), (ss, 65 * spm)];
        let reader = |disk: usize, off: u64, dst: &mut [u8]| -> Result<(), &'static str> {
            match disk {
                0 => read_gpt_disk(off, dst, &hdr_a, &hdr_b),
                1 => {
                    dst.fill(0);
                    if off == 0 && dst.len() == HEADER {
                        dst.copy_from_slice(&hdr_c);
                    }
                    Ok(())
                }
                _ => Err("bad disk"),
            }
        };
        let ra = discover_unique_volume(id_a, &disks, reader).unwrap();
        let rb = discover_unique_volume(id_b, &disks, reader).unwrap();
        let rc = discover_unique_volume(id_c, &disks, reader).unwrap();
        assert_eq!(ra, VolumeRange { disk: 0, base_byte: 20 * MIB, len: 64 * MIB });
        assert_eq!(rb, VolumeRange { disk: 0, base_byte: 90 * MIB, len: 64 * MIB });
        assert_eq!(rc, VolumeRange { disk: 1, base_byte: 0, len: 64 * MIB });

        // Both GPT partitions on disk 0 reserve concurrently without conflict.
        let mut res = Reservations::new();
        assert!(res.acquire(ra).is_ok());
        assert!(res.acquire(rb).is_ok());
        assert!(res.acquire(rc).is_ok());
        res.release(ra);
        res.release(rb);
        res.release(rc);

        // 2. Duplicate ID across GPT (disk 0) and raw namespace (disk 1) fails closed.
        let dup_raw_gpt = |disk: usize, off: u64, dst: &mut [u8]| -> Result<(), &'static str> {
            match disk {
                0 => read_gpt_disk(off, dst, &hdr_a, &hdr_b),
                1 => {
                    dst.fill(0);
                    if off == 0 && dst.len() == HEADER {
                        dst.copy_from_slice(&hdr_a);
                    }
                    Ok(())
                }
                _ => Err("bad disk"),
            }
        };
        assert_eq!(
            discover_unique_volume(id_a, &disks, dup_raw_gpt),
            Err("duplicate Linux home volume")
        );

        // 3. Duplicate ID across two GPT partitions on the same disk fails closed.
        let dup_two_gpt = |disk: usize, off: u64, dst: &mut [u8]| -> Result<(), &'static str> {
            match disk {
                0 => read_gpt_disk(off, dst, &hdr_a, &hdr_a),
                _ => {
                    dst.fill(0);
                    Ok(())
                }
            }
        };
        assert_eq!(
            discover_unique_volume(id_a, &disks, dup_two_gpt),
            Err("duplicate Linux home volume")
        );

        // 4. I/O error reading a verified GPT_VOLUME_TYPE_GUID partition OR a GPT header/table fails closed.
        let io_err_gpt = |disk: usize, off: u64, dst: &mut [u8]| -> Result<(), &'static str> {
            if disk == 0 && off == p_b.1 * ss as u64 {
                return Err("nvme read failed");
            }
            reader(disk, off, dst)
        };
        assert_eq!(
            discover_unique_volume(id_a, &disks, io_err_gpt),
            Err("nvme read failed")
        );

        // Raw disk 0 has id_a and GPT disk 1 clones id_a; LBA 1 read failure on disk 1 must NOT silently grant disk 0.
        let disks_raw_then_gpt = [(ss, 65 * spm), (ss, total_sectors)];
        let io_err_lba1 = |disk: usize, off: u64, dst: &mut [u8]| -> Result<(), &'static str> {
            match disk {
                0 => {
                    dst.fill(0);
                    if off == 0 && dst.len() == HEADER {
                        dst.copy_from_slice(&hdr_a);
                    }
                    Ok(())
                }
                1 => {
                    if off == ss as u64 {
                        return Err("lba1 read error");
                    }
                    read_gpt_disk(off, dst, &hdr_a, &hdr_b)
                }
                _ => Err("bad disk"),
            }
        };
        assert_eq!(
            discover_unique_volume(id_a, &disks_raw_then_gpt, io_err_lba1),
            Err("lba1 read error")
        );
    }

    #[test]
    fn extent_map_validates_coverage_translates_across_extents_and_blocks_overlap() {
        let id = Id::parse("abcdef1234567890abcdef1234567890").unwrap();
        let cap = 64 * MIB;
        let file_size = HEADER as u64 + cap;
        let hdr = id.header(cap);

        // Split across two non-adjacent physical extents (first covers HEADER + 32 MiB, second 32 MiB).
        let ext1 = PhysicalExtent {
            log_start: 0,
            phys_start: 100 * MIB,
            len: HEADER as u64 + 32 * MIB,
        };
        let ext2 = PhysicalExtent {
            log_start: HEADER as u64 + 32 * MIB,
            phys_start: 300 * MIB,
            len: 32 * MIB,
        };
        let (parsed_id, map) = ExtentMap::new(0, &hdr, file_size, 512, &[ext1, ext2]).unwrap();
        assert_eq!(parsed_id, id);
        assert_eq!(map.len, cap);

        // Read straddling the extent boundary at guest offset 32 MiB - 2048 for 4096 bytes.
        let slices = map.translate_slices(32 * MIB - 2048, 4096).unwrap();
        assert_eq!(
            slices,
            vec![
                (100 * MIB + HEADER as u64 + 32 * MIB - 2048, 2048),
                (300 * MIB, 2048),
            ]
        );
        // Out-of-bounds or unaligned requests fail closed.
        assert!(map.translate_slices(cap, 512).is_none());
        assert!(map.translate_slices(3, 512).is_none());
        assert!(map.translate_slices(0, 100).is_none());

        // Sparse hole between ext1 and ext2 must be rejected.
        let hole_ext2 = PhysicalExtent {
            log_start: ext2.log_start + 4096,
            phys_start: ext2.phys_start,
            len: ext2.len - 4096,
        };
        assert!(ExtentMap::new(0, &hdr, file_size, 512, &[ext1, hole_ext2]).is_none());

        // Physically overlapping extents must be rejected.
        let overlap_ext2 = PhysicalExtent {
            log_start: ext2.log_start,
            phys_start: 100 * MIB + 16 * MIB,
            len: ext2.len,
        };
        assert!(ExtentMap::new(0, &hdr, file_size, 512, &[ext1, overlap_ext2]).is_none());

        // Reservations prevent concurrent open of the same extent map or an overlapping range.
        let mut res = Reservations::new();
        let backing = VolumeBacking::Extents(map.clone());
        res.acquire_backing(backing.clone()).unwrap();
        assert!(res.acquire_backing(backing.clone()).is_err());
        let overlapping_range = VolumeRange::new(0, 100 * MIB, 128 * MIB, 64 * MIB, 512).unwrap();
        assert!(res.acquire(overlapping_range).is_err());
        let disjoint_range = VolumeRange::new(0, 500 * MIB, 128 * MIB, 64 * MIB, 512).unwrap();
        res.acquire(disjoint_range).unwrap();
        res.release_backing(&backing);
        res.acquire_backing(backing).unwrap();
    }
}
