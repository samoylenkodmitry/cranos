//! The loader and kernel must agree on every byte that authorizes an update.
//! Checksums detect corruption. They do not authenticate the publisher.

use crate::{BootInfo, board_key::BoardKey, digest::sha256};

pub const MIN_IMAGE: usize = 256 * 1024;
pub const MAX_IMAGE: usize = 128 * 1024 * 1024;
pub const MAX_META: usize = 512;
pub const MAX_TRIES: u8 = 5; // scripts/offline_rebuild_slot_b.sh
pub const RECOVERY: u8 = 0;
pub const CANDIDATE: u8 = 1;
pub const STABLE: u8 = 2;
pub const TRIAL_META: &str = "SLOTB.MET";
pub const TRIAL_IMAGE: &str = "CRANOS_B.ELF";
pub const BANKS: [(&str, &str); 2] = [
    ("STABLE0.MET", "STABLE0.ELF"),
    ("STABLE1.MET", "STABLE1.ELF"),
];

/// A V1 loader supplies only the prefix. Never inspect the tail without the V2 tag.
#[repr(C)]
pub struct BootInfoV2 {
    pub prefix: BootInfo,
    pub update: BootUpdate,
    pub esp_guid: [u8; 16],
    pub hibernate_location: HibernateLocation,
    pub firmware_random: FirmwareRandom,
    pub board_key: BoardKey,
    pub loader_timing: LoaderTiming,
    pub firmware_exit: FirmwareExit,
}

/// Sub-stage raw TSC milestones recorded inside the UEFI bootloader.
///
/// An older loader without this field leaves unrelated bytes here, rejected by the mark.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoaderTiming {
    mark: u64,
    pub entry: u64,
    pub gop: u64,
    pub esp: u64,
    pub kernel: u64,
    pub paging: u64,
    pub exit: u64,
}

impl LoaderTiming {
    const MARK: u64 = u64::from_le_bytes(*b"CRANLDT1");
    pub const NONE: Self = Self {
        mark: 0,
        entry: 0,
        gop: 0,
        esp: 0,
        kernel: 0,
        paging: 0,
        exit: 0,
    };

    pub const fn new(entry: u64, gop: u64, esp: u64, kernel: u64, paging: u64, exit: u64) -> Self {
        Self {
            mark: Self::MARK,
            entry,
            gop,
            esp,
            kernel,
            paging,
            exit,
        }
    }

    pub fn get(&self) -> Option<Self> {
        let monotonic = self.entry <= self.gop
            && self.gop <= self.esp
            && self.esp <= self.kernel
            && self.kernel <= self.paging
            && self.paging <= self.exit;
        (self.mark == Self::MARK && monotonic).then_some(*self)
    }
}

/// The kinds of controllers whose firmware drivers the test of the power-on stops: name, PCI class and subclass.
pub const DRIVER_CLASSES: [(&str, u8, u8); 4] = [
    ("USB", 0x0C, 0x03),
    ("NVMe", 0x01, 0x08),
    ("SATA", 0x01, 0x06),
    ("network", 0x02, 0x00),
];

/// How the firmware used its time at its end. All times are ticks of the TSC.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirmwareExit {
    /// A loader without this field leaves other bytes here.
    mark: u64,
    calls: u64,
    /// The first calls of `ExitBootServices`. The firmware refuses a call after a change of the memory map.
    ticks: [u64; 4],
    /// The number of controllers and the time to stop their drivers, for each of [`DRIVER_CLASSES`].
    stopped: [[u64; 2]; DRIVER_CLASSES.len()],
}

impl FirmwareExit {
    const MARK: u64 = u64::from_le_bytes(*b"CRANEXI1");
    pub const NONE: Self = Self {
        mark: 0,
        calls: 0,
        ticks: [0; 4],
        stopped: [[0; 2]; DRIVER_CLASSES.len()],
    };

    pub const fn begin() -> Self {
        Self {
            mark: Self::MARK,
            ..Self::NONE
        }
    }

    pub fn call(&mut self, ticks: u64) {
        if let Some(place) = self.ticks.get_mut(self.calls as usize) {
            *place = ticks;
        }
        self.calls += 1;
    }

    pub fn stop(&mut self, class: usize, ticks: u64) {
        self.stopped[class][0] += 1;
        self.stopped[class][1] += ticks;
    }

    pub fn get(&self) -> Option<Self> {
        (self.mark == Self::MARK && self.calls > 0).then_some(*self)
    }

    /// Writes the times for the log. `hz` is the clock of the TSC.
    pub fn write(&self, out: &mut impl core::fmt::Write, hz: u64) -> core::fmt::Result {
        let us = |ticks| crate::timing::elapsed_us(0, ticks, hz).unwrap_or(0);
        write!(out, "calls={} us=", self.calls)?;
        for (n, ticks) in self.ticks.iter().take(self.calls as usize).enumerate() {
            write!(out, "{}{}", if n == 0 { "" } else { "," }, us(*ticks))?;
        }
        for ((name, ..), [count, ticks]) in DRIVER_CLASSES.iter().zip(self.stopped) {
            if count > 0 {
                write!(out, " {name}={count}:{}", us(ticks))?;
            }
        }
        Ok(())
    }
}

/// Random bytes of the firmware.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FirmwareRandom {
    /// A loader without this field leaves other bytes here.
    mark: u64,
    bytes: [u8; 64],
}

impl FirmwareRandom {
    const MARK: u64 = u64::from_le_bytes(*b"CRANRND1");
    pub const NONE: Self = Self {
        mark: 0,
        bytes: [0; 64],
    };

    pub const fn new(bytes: [u8; 64]) -> Self {
        Self {
            mark: Self::MARK,
            bytes,
        }
    }

    pub fn bytes(&self) -> Option<&[u8; 64]> {
        (self.mark == Self::MARK).then_some(&self.bytes)
    }
}

/// The EFI variable `HibernateLocation` of systemd. It exists while a Linux system sleeps on a disk.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HibernateLocation {
    /// A loader without this field leaves other bytes here.
    mark: u64,
    exists: u32,
    len: u32,
    text: [u8; 512],
}

impl HibernateLocation {
    const MARK: u64 = u64::from_le_bytes(*b"CRANHIB1");
    pub const NONE: Self = Self {
        mark: Self::MARK,
        exists: 0,
        len: 0,
        text: [0; 512],
    };

    /// Takes the UTF-16 bytes of the variable. The start of a longer text has the important values.
    pub fn new(utf16: &[u8]) -> Self {
        let mut location = Self {
            exists: 1,
            ..Self::NONE
        };
        for (byte, unit) in location.text.iter_mut().zip(utf16.chunks_exact(2)) {
            match u16::from_le_bytes([unit[0], unit[1]]) {
                0 => break,
                unit => *byte = u8::try_from(unit).ok().filter(u8::is_ascii).unwrap_or(b'?'),
            }
            location.len += 1;
        }
        location
    }

    /// Returns the text of the variable, or nothing without a variable.
    pub fn text(&self) -> Option<&str> {
        if self.mark != Self::MARK || self.exists == 0 {
            return None;
        }
        Some(
            self.text
                .get(..self.len as usize)
                .and_then(|text| str::from_utf8(text).ok())
                .unwrap_or(""),
        )
    }
}

const _: () = assert!(size_of::<BootInfoV2>() <= 4096);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootUpdate {
    pub generation: u64,
    pub active_kernel_sha256: [u8; 32],
    pub trial_metadata_sha256: [u8; 32],
    pub trial_boot: u8,
}

impl BootUpdate {
    pub fn verified(generation: u64, hash: [u8; 32]) -> Self {
        Self {
            generation,
            active_kernel_sha256: hash,
            trial_metadata_sha256: [0; 32],
            trial_boot: 0,
        }
    }

    pub fn trial(generation: u64, hash: [u8; 32], consumed: &[u8]) -> Self {
        Self {
            trial_metadata_sha256: sha256(consumed),
            trial_boot: 1,
            ..Self::verified(generation, hash)
        }
    }

    pub fn can_promote(&self, health: Option<&Self>, raw: &[u8], image: Image) -> bool {
        health == Some(self)
            && self.trial_boot == 1
            && self.generation > 0
            && self.active_kernel_sha256 == image.hash
            && self.trial_metadata_sha256 == sha256(raw)
            && Candidate::decode(raw).is_some_and(|m| !m.promoted && m.image == image)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub size: usize,
    pub hash: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub image: Image,
    pub tries: u8,
    pub promoted: bool,
    digit: usize,
    mirrored: bool,
}

impl Candidate {
    /// Old installers use one digit. New records mirror the count so that a
    /// torn decrement cannot grant additional attempts or become a promotion.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() > MAX_META {
            return None;
        }
        let text = core::str::from_utf8(raw).ok()?;
        let (mut tries, mut promoted, mut size, mut hash) = (None, None, None, None);
        for line in text.lines().map(str::trim).filter(|s| !s.is_empty()) {
            let (key, value) = line.split_once('=')?;
            let v = value.trim();
            match key.trim() {
                "tries" if tries.is_none() => {
                    let mirrored = match v.as_bytes() {
                        [_] => false,
                        [a, b'/', b] if a == b => true,
                        _ => return None,
                    };
                    let n = v.as_bytes()[0].checked_sub(b'0')?;
                    if n > MAX_TRIES {
                        return None;
                    }
                    tries = Some((n, v.as_ptr() as usize - raw.as_ptr() as usize, mirrored));
                }
                "promoted" if promoted.is_none() => {
                    promoted = Some(match v {
                        "0" => false,
                        "1" => true,
                        _ => return None,
                    });
                }
                "size" if size.is_none() && v.bytes().all(|b| b.is_ascii_digit()) => {
                    size = Some(v.parse::<usize>().ok()?);
                }
                "sha256"
                    if hash.is_none()
                        && v.len() == 64
                        && v.bytes().all(|b| b.is_ascii_hexdigit()) =>
                {
                    let mut bytes = [0; 32];
                    for (i, b) in bytes.iter_mut().enumerate() {
                        *b = u8::from_str_radix(&v[i * 2..i * 2 + 2], 16).ok()?;
                    }
                    hash = Some(bytes);
                }
                _ => return None,
            }
        }
        let (tries, digit, mirrored) = tries?;
        let (promoted, size, hash) = (promoted?, size?, hash?);
        if promoted && (mirrored || tries != 0) {
            return None;
        }
        // The old clear endpoint wrote this exact tombstone to request A.
        let clear = !promoted && tries == 0 && size == 0 && hash == [0; 32];
        if !clear && !(MIN_IMAGE..=MAX_IMAGE).contains(&size) {
            return None;
        }
        Some(Self {
            image: Image { size, hash },
            tries,
            promoted,
            digit,
            mirrored,
        })
    }

    /// Commit one debit. Any failure costs at most one attempt and never
    /// grants permission to boot. The read must use a newly opened handle.
    pub fn consume(
        self,
        raw: &mut [u8],
        mut file: impl TrialFile,
        read_back: impl FnOnce(&mut [u8]) -> Option<usize>,
    ) -> Option<()> {
        if self.promoted || self.tries == 0 || *raw.get(self.digit)? != b'0' + self.tries {
            return None;
        }
        let width = if self.mirrored { 3 } else { 1 };
        let count = raw.get_mut(self.digit..self.digit + width)?;
        if self.mirrored && (count[1] != b'/' || count[2] != b'0' + self.tries) {
            return None;
        }
        count[0] -= 1;
        if self.mirrored {
            count[2] = count[0];
        }
        file.seek(self.digit)?;
        if file.write(count)? != width {
            return None;
        }
        file.flush()?;
        file.close()?;
        let mut check = [0; MAX_META];
        let n = read_back(&mut check)?;
        (check.get(..n)? == raw).then_some(())
    }
}

pub trait TrialFile {
    fn seek(&mut self, offset: usize) -> Option<()>;
    fn write(&mut self, count: &[u8]) -> Option<usize>;
    fn flush(&mut self) -> Option<()>;
    fn close(self) -> Option<()>;
}

/// Two independent commit records rotate. The old bank is untouched while
/// publishing an image and its generation to the other bank, in that order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stable {
    pub generation: u64,
    pub image: Image,
}

impl Stable {
    pub const LEN: usize = 88;

    pub fn encode(self) -> [u8; Self::LEN] {
        let mut b = [0; Self::LEN];
        b[..8].copy_from_slice(b"CRANST01");
        b[8..16].copy_from_slice(&self.generation.to_le_bytes());
        b[16..24].copy_from_slice(&(self.image.size as u64).to_le_bytes());
        b[24..56].copy_from_slice(&self.image.hash);
        let sum = sha256(&b[..56]);
        b[56..].copy_from_slice(&sum);
        b
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() != Self::LEN || &b[..8] != b"CRANST01" || sha256(&b[..56]) != b[56..] {
            return None;
        }
        let generation = u64::from_le_bytes(b[8..16].try_into().ok()?);
        let size = usize::try_from(u64::from_le_bytes(b[16..24].try_into().ok()?)).ok()?;
        if generation == 0 || !(MIN_IMAGE..=MAX_IMAGE).contains(&size) {
            return None;
        }
        Some(Self {
            generation,
            image: Image {
                size,
                hash: b[24..56].try_into().ok()?,
            },
        })
    }
}

/// The kernel uses the same order as EFI when selecting the bank to preserve.
pub fn newest_first(banks: &[Option<Stable>; 2]) -> [usize; 2] {
    if banks[1].map(|s| s.generation) > banks[0].map(|s| s.generation) {
        [1, 0]
    } else {
        [0, 1]
    }
}

/// Extracts the 16-byte raw GPT `UniquePartitionGUID` from a single UEFI Hard Drive Media Device
/// Path node (`Type = 0x04`, `SubType = 0x01`, `PartitionFormat = 0x02`, `SignatureType = 0x02`),
/// rejecting non-GPT, non-GUID, malformed, truncated, and all-zero nodes.
pub fn parse_hard_drive_gpt_guid(node: &[u8]) -> Option<[u8; 16]> {
    if node.len() < 42 || node[0] != 0x04 || node[1] != 0x01 {
        return None;
    }
    let declared_len = usize::from(u16::from_le_bytes([node[2], node[3]]));
    if declared_len < 42 || declared_len > node.len() {
        return None;
    }
    if node[40] != 0x02 || node[41] != 0x02 {
        return None;
    }
    let guid: [u8; 16] = node[24..40].try_into().ok()?;
    (guid != [0u8; 16]).then_some(guid)
}

/// Walks a UEFI device path byte buffer one node at a time and returns the first non-zero GPT
/// `UniquePartitionGUID` found in a Hard Drive Media Device Path node. Stops at End Entire Device
/// Path (`0x7f, 0xff`), continues across End Instance (`0x7f, 0x01`), and fails closed on
/// malformed node lengths (`< 4` or exceeding the slice).
pub fn parse_device_path_gpt_guid(bytes: &[u8]) -> Option<[u8; 16]> {
    let mut offset = 0usize;
    while offset + 4 <= bytes.len() {
        let ty = bytes[offset];
        let sub = bytes[offset + 1];
        let len = usize::from(u16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]));
        if len < 4 || len > bytes.len() - offset {
            return None;
        }
        if ty == 0x7f && sub == 0xff {
            return None;
        }
        if let Some(guid) = parse_hard_drive_gpt_guid(&bytes[offset..offset + len]) {
            return Some(guid);
        }
        offset += len;
    }
    None
}

#[cfg(test)]
#[path = "tests/slots_tests.rs"]
mod tests;
