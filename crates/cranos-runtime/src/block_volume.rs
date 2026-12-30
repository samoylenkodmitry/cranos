//! A trusted installation selects an opaque block volume by ID. The guest
//! sees sector zero of its filesystem and cannot address the identity header.
use alloc::string::String;
#[cfg(test)]
use alloc::vec;
use alloc::vec::Vec;

pub const HEADER: usize = 4096;
const MIB: u64 = 1 << 20;

/// Dedicated GPT partition type GUID for writable `CRANVOL1` guest home volumes:
/// `c2a40501-7c65-4e54-9a43-564f4c554d45` (UEFI mixed-endian on-disk layout).
pub const GPT_VOLUME_TYPE_GUID: [u8; 16] = [
    0x01, 0x05, 0xa4, 0xc2, 0x65, 0x7c, 0x54, 0x4e, 0x9a, 0x43, 0x56, 0x4f, 0x4c, 0x55, 0x4d, 0x45,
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

    /// Formats `self` as a 32-byte lowercase ASCII hex buffer on the stack with zero heap allocations.
    pub fn to_hex_buf(self) -> [u8; 32] {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut buf = [0u8; 32];
        for (i, b) in self.0.into_iter().enumerate() {
            buf[i * 2] = HEX[(b >> 4) as usize];
            buf[i * 2 + 1] = HEX[(b & 0x0f) as usize];
        }
        buf
    }

    /// Writes `self` as 32 lowercase ASCII hex characters directly into `out` with zero extra allocations.
    pub fn to_hex_into(self, out: &mut String) {
        out.clear();
        let buf = self.to_hex_buf();
        out.push_str(core::str::from_utf8(&buf).unwrap_or(""));
    }

    pub fn to_hex(self) -> String {
        let mut out = String::with_capacity(32);
        self.to_hex_into(&mut out);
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

/// Returns the places of `[offset, offset + len)` on the disk and their lengths. `None` is a part without data. The
/// extents have the order of the file, and the places end at the end of the file at `bytes`.
pub fn places(
    extents: &[PhysicalExtent],
    bytes: u64,
    offset: u64,
    len: usize,
) -> Vec<(Option<u64>, usize)> {
    let end = offset.saturating_add(len as u64).min(bytes);
    let (mut at, mut found) = (offset, Vec::with_capacity(4));
    let mut next = extents.partition_point(|extent| extent.log_start + extent.len <= offset);
    while at < end {
        let (place, stop) = match extents.get(next) {
            Some(extent) if extent.log_start <= at => {
                next += 1;
                let place = extent.phys_start + (at - extent.log_start);
                (Some(place), extent.log_start + extent.len)
            }
            Some(extent) => (None, extent.log_start),
            None => (None, end),
        };
        let take = stop.min(end) - at;
        found.push((place, take as usize));
        at += take;
    }
    found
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
        // Reject any physical block aliasing inside the extent list (stack-first up to 32 spans).
        const INLINE_SPANS: usize = 32;
        if extents.len() <= INLINE_SPANS {
            let mut inline_spans = [(0u64, 0u64); INLINE_SPANS];
            for (slot, e) in inline_spans.iter_mut().zip(&extents) {
                *slot = (e.phys_start, e.phys_start + e.len);
            }
            let spans = &mut inline_spans[..extents.len()];
            spans.sort_unstable_by_key(|&(start, _)| start);
            for pair in spans.windows(2) {
                if pair[0].1 > pair[1].0 {
                    return None;
                }
            }
        } else {
            let mut phys_spans = Vec::with_capacity(extents.len());
            for e in &extents {
                phys_spans.push((e.phys_start, e.phys_start + e.len));
            }
            phys_spans.sort_unstable_by_key(|&(start, _)| start);
            for pair in phys_spans.windows(2) {
                if pair[0].1 > pair[1].0 {
                    return None;
                }
            }
        }
        Some((id, Self { disk, len, extents }))
    }

    pub fn extents(&self) -> &[PhysicalExtent] {
        &self.extents
    }

    /// Translates guest byte range `[offset, offset + len)` (sector-aligned within `[0, self.len)`)
    /// directly into `out`, reusing `out` capacity for zero steady-state allocations.
    pub fn translate_slices_into(
        &self,
        offset: u64,
        len: usize,
        out: &mut Vec<(u64, usize)>,
    ) -> Option<()> {
        let mut rel = translate(self.len, offset, len)?;
        out.clear();
        if len == 0 {
            return Some(());
        }
        let mut rem = len;
        let mut idx = match self.extents.binary_search_by_key(&rel, |e| e.log_start) {
            Ok(i) => i,
            Err(i) => i.checked_sub(1)?,
        };
        while rem > 0 {
            let ext = *self.extents.get(idx)?;
            let ext_end = ext.log_start.checked_add(ext.len)?;
            if rel < ext.log_start || rel >= ext_end {
                out.clear();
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
        Some(())
    }

    /// Translates guest byte range `[offset, offset + len)` (sector-aligned within `[0, self.len)`)
    /// into one or more `(phys_byte_start, chunk_len)` slices inside verified physical extents.
    pub fn translate_slices(&self, offset: u64, len: usize) -> Option<Vec<(u64, usize)>> {
        if len == 0 {
            let _ = translate(self.len, offset, len)?;
            return Some(Vec::new());
        }
        let mut out = Vec::with_capacity(2);
        self.translate_slices_into(offset, len, &mut out)?;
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

    pub fn is_empty(&self) -> bool {
        self.len() == 0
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
        if self
            .active
            .iter()
            .any(|existing| existing.overlaps(&backing))
        {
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
    if num_entries == 0 || !(128..=512).contains(&entry_size) || !entry_size.is_power_of_two() {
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

/// Reusable scratch buffers for zero-allocation multi-disk `CRANVOL1` discovery.
#[derive(Clone, Debug, Default)]
pub struct BlockVolumeScanScratch {
    pri_entries: Vec<u8>,
    bak_entries: Vec<u8>,
    ranges: Vec<(u64, u64)>,
    parts: Vec<GptPartition>,
    vols: Vec<DiscoveredVolume>,
}

impl BlockVolumeScanScratch {
    /// Creates an empty reusable volume scan scratch workspace.
    pub const fn new() -> Self {
        Self {
            pri_entries: Vec::new(),
            bak_entries: Vec::new(),
            ranges: Vec::new(),
            parts: Vec::new(),
            vols: Vec::new(),
        }
    }
}

/// Verifies primary/backup GPT agreement, full-table CRC32, partition bounds, and pairwise
/// non-overlap across all entries, writing aligned `GPT_VOLUME_TYPE_GUID` partitions directly
/// into `out` (stack-first for standard `<= 128`-entry GPT tables).
pub fn verify_gpt_volume_partitions_into(
    primary_hdr: &GptHeader,
    backup_hdr: &GptHeader,
    primary_entries: &[u8],
    backup_entries: &[u8],
    sector_size: usize,
    total_sectors: u64,
    out: &mut Vec<GptPartition>,
) -> Option<()> {
    let mut spill = Vec::new();
    verify_gpt_volume_partitions_core(
        primary_hdr,
        backup_hdr,
        primary_entries,
        backup_entries,
        sector_size,
        total_sectors,
        &mut spill,
        out,
    )
}

#[expect(clippy::too_many_arguments)]
fn verify_gpt_volume_partitions_core(
    primary_hdr: &GptHeader,
    backup_hdr: &GptHeader,
    primary_entries: &[u8],
    backup_entries: &[u8],
    sector_size: usize,
    total_sectors: u64,
    spill_ranges: &mut Vec<(u64, u64)>,
    out: &mut Vec<GptPartition>,
) -> Option<()> {
    out.clear();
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

    if primary_hdr.entry_size < 48 {
        return None;
    }
    const INLINE_GPT_RANGES: usize = 16;
    let ss = sector_size as u64;
    let disk_bytes = total_sectors.checked_mul(ss)?;
    let mut inline_ranges = [(0u64, 0u64); INLINE_GPT_RANGES];
    let mut inline_len = 0usize;
    let mut use_spill = false;

    for (idx, ent) in primary_entries
        .chunks_exact(primary_hdr.entry_size)
        .enumerate()
    {
        let type_guid = &ent[..16];
        let first_lba = le64(ent, 32);
        let last_lba_ent = le64(ent, 40);
        if type_guid == [0u8; 16] {
            if first_lba != 0 || last_lba_ent != 0 {
                out.clear();
                return None;
            }
            continue;
        }
        if first_lba < primary_hdr.first_usable_lba
            || last_lba_ent > primary_hdr.last_usable_lba
            || first_lba > last_lba_ent
        {
            out.clear();
            return None;
        }
        let byte_start = first_lba.checked_mul(ss)?;
        let sectors = last_lba_ent.checked_sub(first_lba)?.checked_add(1)?;
        let byte_len = sectors.checked_mul(ss)?;
        let byte_end = byte_start.checked_add(byte_len)?;
        if byte_end > disk_bytes {
            out.clear();
            return None;
        }
        if !use_spill && inline_len < INLINE_GPT_RANGES {
            inline_ranges[inline_len] = (byte_start, byte_end);
            inline_len += 1;
        } else {
            if !use_spill {
                use_spill = true;
                spill_ranges.clear();
                spill_ranges.extend_from_slice(&inline_ranges[..inline_len]);
            }
            spill_ranges.push((byte_start, byte_end));
        }
        if type_guid == GPT_VOLUME_TYPE_GUID
            && byte_start.is_multiple_of(HEADER as u64)
            && byte_start.is_multiple_of(ss)
            && byte_len.is_multiple_of(ss)
            && byte_len >= (HEADER as u64) + 64 * MIB
        {
            out.push(GptPartition {
                part_num: idx + 1,
                byte_start,
                byte_len,
            });
        }
    }

    let range_slice: &mut [(u64, u64)] = if use_spill {
        spill_ranges.as_mut_slice()
    } else {
        &mut inline_ranges[..inline_len]
    };
    range_slice.sort_unstable_by_key(|&(start, _)| start);
    for pair in range_slice.windows(2) {
        if pair[0].1 > pair[1].0 {
            out.clear();
            return None;
        }
    }

    Some(())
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
    let mut volumes = Vec::new();
    verify_gpt_volume_partitions_into(
        primary_hdr,
        backup_hdr,
        primary_entries,
        backup_entries,
        sector_size,
        total_sectors,
        &mut volumes,
    )?;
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
    scratch: &mut BlockVolumeScanScratch,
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
    let mut pri_sec_buf = [0u8; HEADER];
    let mut bak_sec_buf = [0u8; HEADER];
    let pri_sec = &mut pri_sec_buf[..sector_size];
    let bak_sec = &mut bak_sec_buf[..sector_size];
    read_bytes(disk, ss, pri_sec)?;
    read_bytes(disk, last_lba.saturating_mul(ss), bak_sec)?;
    let Some(pri_hdr) = parse_gpt_header(pri_sec, 1, last_lba, sector_size, total_sectors) else {
        return Ok(());
    };
    let Some(bak_hdr) = parse_gpt_header(bak_sec, last_lba, 1, sector_size, total_sectors) else {
        return Ok(());
    };
    let table_bytes = pri_hdr.table_bytes();
    if bak_hdr.table_bytes() != table_bytes {
        return Ok(());
    }
    scratch.pri_entries.resize(table_bytes, 0);
    scratch.bak_entries.resize(table_bytes, 0);
    read_bytes(
        disk,
        pri_hdr.entries_lba.saturating_mul(ss),
        &mut scratch.pri_entries[..table_bytes],
    )?;
    read_bytes(
        disk,
        bak_hdr.entries_lba.saturating_mul(ss),
        &mut scratch.bak_entries[..table_bytes],
    )?;
    if verify_gpt_volume_partitions_core(
        &pri_hdr,
        &bak_hdr,
        &scratch.pri_entries[..table_bytes],
        &scratch.bak_entries[..table_bytes],
        sector_size,
        total_sectors,
        &mut scratch.ranges,
        &mut scratch.parts,
    )
    .is_none()
    {
        return Ok(());
    }
    for part in &scratch.parts {
        let mut part_hdr = [0u8; HEADER];
        read_bytes(disk, part.byte_start, &mut part_hdr)?;
        let Some((id, len)) = parse_header(&part_hdr, part.byte_len) else {
            continue;
        };
        let Some(range) = VolumeRange::new(disk, part.byte_start, part.byte_len, len, sector_size)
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

/// Lists every verified raw or GPT `CRANVOL1` home volume across all readable disks into `out`,
/// reusing `scratch` and `out` buffers with zero heap allocations in steady state.
pub fn discover_all_volumes_into<F>(
    disks: &[(usize, u64)],
    mut read_bytes: F,
    scratch: &mut BlockVolumeScanScratch,
    out: &mut Vec<DiscoveredVolume>,
) where
    F: FnMut(usize, u64, &mut [u8]) -> Result<(), &'static str>,
{
    out.clear();
    for (disk, &(sector_size, total_sectors)) in disks.iter().enumerate() {
        let before = out.len();
        if scan_disk_volumes(
            disk,
            sector_size,
            total_sectors,
            &mut read_bytes,
            scratch,
            out,
        )
        .is_err()
        {
            out.truncate(before);
        }
    }
    for i in 0..out.len() {
        for j in (i + 1)..out.len() {
            if out[i].id == out[j].id {
                out[i].duplicate = true;
                out[j].duplicate = true;
            }
        }
    }
}

/// Lists every verified raw or GPT `CRANVOL1` home volume across all readable disks.
///
/// Unreadable disks are skipped for display purposes; duplicate IDs across disks/partitions
/// are marked with `duplicate = true` so management UIs can flag conflicts.
pub fn discover_all_volumes<F>(disks: &[(usize, u64)], read_bytes: F) -> Vec<DiscoveredVolume>
where
    F: FnMut(usize, u64, &mut [u8]) -> Result<(), &'static str>,
{
    let mut found = Vec::new();
    let mut scratch = BlockVolumeScanScratch::new();
    discover_all_volumes_into(disks, read_bytes, &mut scratch, &mut found);
    found
}

/// Zero-allocation steady-state variant of [`discover_unique_volume`] reusing `scratch`.
pub fn discover_unique_volume_with_scratch<F>(
    id: Id,
    disks: &[(usize, u64)],
    mut read_bytes: F,
    scratch: &mut BlockVolumeScanScratch,
) -> Result<VolumeRange, &'static str>
where
    F: FnMut(usize, u64, &mut [u8]) -> Result<(), &'static str>,
{
    let mut found = core::mem::take(&mut scratch.vols);
    found.clear();
    let res = (|| {
        for (disk, &(sector_size, total_sectors)) in disks.iter().enumerate() {
            scan_disk_volumes(
                disk,
                sector_size,
                total_sectors,
                &mut read_bytes,
                scratch,
                &mut found,
            )?;
        }
        let mut selected: Option<VolumeRange> = None;
        for &vol in &found {
            if vol.id == id && selected.replace(vol.range).is_some() {
                return Err("duplicate Linux home volume");
            }
        }
        selected.ok_or("Linux home volume unavailable")
    })();
    scratch.vols = found;
    res
}

/// Scans all raw namespaces and verified primary+backup GPT `GPT_VOLUME_TYPE_GUID` partitions
/// across all NVMe disks, returning the unique `VolumeRange` matching `id` or failing closed on
/// missing/ambiguous/duplicate volumes or I/O errors inside candidate disks/partitions.
pub fn discover_unique_volume<F>(
    id: Id,
    disks: &[(usize, u64)],
    read_bytes: F,
) -> Result<VolumeRange, &'static str>
where
    F: FnMut(usize, u64, &mut [u8]) -> Result<(), &'static str>,
{
    let mut scratch = BlockVolumeScanScratch::new();
    discover_unique_volume_with_scratch(id, disks, read_bytes, &mut scratch)
}

#[cfg(test)]
#[path = "tests/block_volume_tests.rs"]
mod tests;
