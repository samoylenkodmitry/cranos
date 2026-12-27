//! The part of ACPI that puts the computer to sleep (S3) or turns it off (S5): the control
//! registers and FACS pointer from the FADT, the `_S3_` and `_S5_` sleep-type packages from the
//! DSDT/SSDTs, FACS waking-vector validation, and the real-mode -> long-mode S3 waking trampoline.
//!
//! The sleep packages are data in the byte code of the DSDT/SSDTs. This module reads only those
//! static packages without interpreting AML byte code.

pub(crate) const HEADER: usize = 36;
const SLEEP_TYPE: u16 = 0b111 << 10;
const SLEEP_ENABLE: u16 = 1 << 13;

/// `PM1_STS`: the person pressed the power button.
pub const POWER_BUTTON_STATUS: u16 = 1 << 8;
/// `PM1_STS`: the person pressed the sleep button.
pub const SLEEP_BUTTON_STATUS: u16 = 1 << 9;
/// `PM1_STS`: the computer woke up. A one clears it.
pub const WAKE_STATUS: u16 = 1 << 15;
/// `PM1_CNT`: the firmware leaves the power events to the system.
pub const ACPI_MODE: u16 = 1;

/// Minimum architectural length of an ACPI Firmware ACPI Control Structure (`FACS`).
pub const FACS_MIN_LEN: usize = 64;
/// Byte offset of `Firmware_Waking_Vector` (`u32`) inside `FACS`.
pub const FACS_WAKING_VECTOR_OFFSET: usize = 12;
/// Byte offset of `X_Firmware_Waking_Vector` (`u64`) inside `FACS`.
pub const FACS_X_WAKING_VECTOR_OFFSET: usize = 24;
/// Byte offset of `OSPM_Flags` (`u32`) inside `FACS`.
pub const FACS_OSPM_FLAGS_OFFSET: usize = 36;
/// `FACS.Flags`: firmware supports 64-bit protected/long-mode wake via `X_Firmware_Waking_Vector`.
pub const FACS_FLAG_64BIT_WAKE_SUPPORTED: u32 = 1 << 1;
/// `FACS.OSPM_Flags`: requests 64-bit wake; must be cleared when using the 32-bit real-mode vector.
pub const FACS_OSPM_FLAG_64BIT_WAKE: u32 = 1 << 0;
/// Exclusive upper bound of x86 real-mode physical memory (`1 MiB`) for `Firmware_Waking_Vector`.
pub const REAL_MODE_LIMIT: u32 = 0x0010_0000;
/// Highest 4 KiB-aligned conventional page below EBDA (`0x9F000`) eligible for the waking trampoline.
pub const TRAMPOLINE_MAX_PAGE: u32 = 0x0009_E000;
/// Byte size of the 16-bit real-mode -> 32-bit protected-mode -> 64-bit long-mode S3 waking trampoline.
pub const S3_TRAMPOLINE_LEN: usize = 198;
/// Byte offset of `S3WakeState` within the 4 KiB S3 waking page (`base + 0x100`).
pub const S3_WAKE_STATE_OFFSET: u32 = 0x100;
/// Byte offset of `woke_flag` (`u32`) within the 4 KiB S3 waking page (`base + 0x1BC`).
pub const S3_WAKE_WOKE_FLAG_OFFSET: u32 = S3_WAKE_STATE_OFFSET + 0xBC;
/// Magic marker stored in `S3WakeState` (`"S3WAKEUP"`).
pub const S3_WAKE_MAGIC: u64 = 0x5333_5741_4B45_5550;

const FLAG_CONTROL_METHOD_BUTTON: u32 = 1 << 4;
const FLAG_CONTROL_METHOD_SLEEP_BUTTON: u32 = 1 << 5;
const FLAG_HARDWARE_REDUCED: u32 = 1 << 20;

/// The sleep types (`SLP_TYPa`, `SLP_TYPb`) for the two PM1 control registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SleepType {
    pub a: u8,
    pub b: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepError {
    /// No table holds a valid package.
    Missing,
    /// Two packages differ. The byte code selects one of them at run time.
    Ambiguous,
}

/// Errors encountered while validating or updating an ACPI `FACS` table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FacsError {
    /// Buffer is shorter than [`FACS_MIN_LEN`] (64 bytes).
    TooShort,
    /// Table signature does not match `"FACS"`.
    BadSignature,
    /// Declared `Length` field is below 64 bytes or exceeds the available buffer.
    InvalidLength,
    /// Waking vector is not a valid 16-byte-aligned real-mode address in `[0x1000, 1 MiB)`.
    InvalidWakingVector,
}

/// Validated fields of the ACPI Firmware ACPI Control Structure (`FACS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FacsHeader {
    pub length: u32,
    pub hardware_signature: u32,
    pub firmware_waking_vector: u32,
    pub flags: u32,
    pub x_firmware_waking_vector: u64,
    pub version: u8,
    pub ospm_flags: u32,
}

/// The I/O ports for sleep, power off, and the power button.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerPorts {
    pub control_a: u16,
    pub control_b: Option<u16>,
    /// `PM1_STS` of each block. Its enable register follows directly.
    pub status_a: Option<u16>,
    pub status_b: Option<u16>,
    /// The port and the value that turn ACPI mode on. The firmware of some computers has none.
    pub enable: Option<(u16, u8)>,
    /// The power button sets a bit in `PM1_STS`. Without it the button needs byte code.
    pub fixed_button: bool,
    /// The sleep button sets `SLEEP_BUTTON_STATUS` in `PM1_STS` when FADT `SLP_BUTTON` is clear.
    pub fixed_sleep_button: bool,
}

/// Two-step (`prepare` then `trigger`) PM1 control register writes for one PM1 block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SleepRegisterWrites {
    pub port: u16,
    pub prepare: u16,
    pub trigger: u16,
}

/// Complete PM1 status-clear and control-register write plan for entering ACPI S3 sleep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S3SleepWrites {
    pub clear_status_a: Option<u16>,
    pub clear_status_b: Option<u16>,
    pub pm1a: SleepRegisterWrites,
    pub pm1b: Option<SleepRegisterWrites>,
}

/// Reads the ports from the bytes of the FADT.
pub fn power_ports(fadt: &[u8]) -> Option<PowerPorts> {
    if fadt.get(..4)? != b"FACP" {
        return None;
    }
    let flags = u32_at(fadt, 112).unwrap_or(0);
    // Such a computer has no PM1 registers.
    if flags & FLAG_HARDWARE_REDUCED != 0 {
        return None;
    }
    let status_len = fadt.get(88).copied().unwrap_or(0);
    let status = |block, extended| {
        (status_len >= 4)
            .then(|| port(fadt, block, extended))
            .flatten()
    };
    let enable = match (port_u32(fadt, 48), fadt.get(52).copied()) {
        (Some(command), Some(value)) if value != 0 => Some((command, value)),
        _ => None,
    };
    let status_a = status(56, 148);
    Some(PowerPorts {
        control_a: port(fadt, 64, 172)?,
        control_b: port(fadt, 68, 184),
        status_a,
        status_b: status(60, 160),
        enable,
        fixed_button: status_a.is_some() && flags & FLAG_CONTROL_METHOD_BUTTON == 0,
        fixed_sleep_button: status_a.is_some() && flags & FLAG_CONTROL_METHOD_SLEEP_BUTTON == 0,
    })
}

/// Extracts the physical address of the ACPI `FACS` table from the FADT (`FACP`).
///
/// Per ACPI 6.5 Section 5.2.9, prefers the 64-bit `X_FIRMWARE_CTRL` field (offset 132) when
/// present and non-zero, falling back to 32-bit `FIRMWARE_CTRL` (offset 36). Returns `None`
/// for non-FADT tables, hardware-reduced ACPI platforms (`HW_REDUCED_ACPI`), or zero addresses.
pub fn facs_address(fadt: &[u8]) -> Option<u64> {
    if fadt.get(..4)? != b"FACP" {
        return None;
    }
    let flags = u32_at(fadt, 112).unwrap_or(0);
    if flags & FLAG_HARDWARE_REDUCED != 0 {
        return None;
    }
    u64_at(fadt, 132)
        .filter(|&addr| addr != 0)
        .or_else(|| u32_at(fadt, 36).filter(|&addr| addr != 0).map(u64::from))
}

/// Validates and parses an ACPI `FACS` table buffer (minimum 64 bytes).
pub fn parse_facs(facs: &[u8]) -> Result<FacsHeader, FacsError> {
    if facs.len() < FACS_MIN_LEN {
        return Err(FacsError::TooShort);
    }
    if &facs[..4] != b"FACS" {
        return Err(FacsError::BadSignature);
    }
    let length = u32_at(facs, 4).ok_or(FacsError::TooShort)?;
    if (length as usize) < FACS_MIN_LEN || (length as usize) > facs.len() {
        return Err(FacsError::InvalidLength);
    }
    Ok(FacsHeader {
        length,
        hardware_signature: u32_at(facs, 8).unwrap_or(0),
        firmware_waking_vector: u32_at(facs, FACS_WAKING_VECTOR_OFFSET).unwrap_or(0),
        flags: u32_at(facs, 20).unwrap_or(0),
        x_firmware_waking_vector: u64_at(facs, FACS_X_WAKING_VECTOR_OFFSET).unwrap_or(0),
        version: facs[32],
        ospm_flags: u32_at(facs, FACS_OSPM_FLAGS_OFFSET).unwrap_or(0),
    })
}

/// Validates a physical address for use as a 16-bit real-mode `FACS.firmware_waking_vector`.
///
/// Must lie above page 0 (`>= 0x1000`), strictly below `1 MiB`, and be 16-byte aligned so
/// firmware enters with `CS = vector >> 4` and `IP = 0`.
pub fn validate_waking_vector(phys: u64) -> Option<u32> {
    if (0x1000..u64::from(REAL_MODE_LIMIT)).contains(&phys) && (phys & 0x0F) == 0 {
        Some(phys as u32)
    } else {
        None
    }
}

/// Updates `FACS.firmware_waking_vector` for legacy real-mode S3 wakeup (or clears it to `0`),
/// zeroing `X_Firmware_Waking_Vector` and clearing `OSPM_Flags.64BIT_WAKE_F` per ACPI 6.5.
pub fn set_facs_waking_vector(facs: &mut [u8], waking_vector: u32) -> Result<(), FacsError> {
    let _hdr = parse_facs(facs)?;
    if waking_vector != 0 && validate_waking_vector(u64::from(waking_vector)).is_none() {
        return Err(FacsError::InvalidWakingVector);
    }
    facs[FACS_WAKING_VECTOR_OFFSET..FACS_WAKING_VECTOR_OFFSET + 4]
        .copy_from_slice(&waking_vector.to_le_bytes());
    facs[FACS_X_WAKING_VECTOR_OFFSET..FACS_X_WAKING_VECTOR_OFFSET + 8].fill(0);
    let ospm = u32_at(facs, FACS_OSPM_FLAGS_OFFSET).unwrap_or(0) & !FACS_OSPM_FLAG_64BIT_WAKE;
    facs[FACS_OSPM_FLAGS_OFFSET..FACS_OSPM_FLAGS_OFFSET + 4].copy_from_slice(&ospm.to_le_bytes());
    Ok(())
}

/// Computes the standard ACPI byte-wrapping checksum (a valid SDT table sums to `0`).
pub fn acpi_checksum(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b))
}

// The extended address wins when it names an I/O port. Older tables have only the short one.
fn port(fadt: &[u8], block: usize, extended: usize) -> Option<u16> {
    const SYSTEM_IO: u8 = 1;
    let wide = (fadt.get(extended) == Some(&SYSTEM_IO))
        .then(|| fadt.get(extended + 4..extended + 12))
        .flatten()
        .and_then(|raw| u16::try_from(u64::from_le_bytes(raw.try_into().ok()?)).ok())
        .filter(|port| *port != 0);
    wide.or_else(|| port_u32(fadt, block))
}

fn port_u32(table: &[u8], at: usize) -> Option<u16> {
    u32_at(table, at)
        .and_then(|raw| u16::try_from(raw).ok())
        .filter(|port| *port != 0)
}

fn u32_at(table: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(table.get(at..at + 4)?.try_into().ok()?))
}

fn u64_at(table: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(table.get(at..at + 8)?.try_into().ok()?))
}

/// Finds `Name (_S5_, Package () { .. })` in the DSDT and the SSDTs.
pub fn find_s5<'a>(tables: impl IntoIterator<Item = &'a [u8]>) -> Result<SleepType, SleepError> {
    find_sleep_package(tables, b"_S5_")
}

/// Finds `Name (_S3_, Package () { .. })` in the DSDT and the SSDTs.
pub fn find_s3<'a>(tables: impl IntoIterator<Item = &'a [u8]>) -> Result<SleepType, SleepError> {
    find_sleep_package(tables, b"_S3_")
}

#[inline]
fn next_name_op(code: &[u8], from: usize) -> Option<usize> {
    const NAME_OP: u8 = 0x08;
    const LO_08: u64 = 0x0808_0808_0808_0808;
    const ONE_BITS: u64 = 0x0101_0101_0101_0101;
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;

    let slice = code.get(from..)?;
    let (chunks, rem) = slice.as_chunks::<8>();
    let mut base = from;
    for c in chunks {
        let x = u64::from_le_bytes(*c) ^ LO_08;
        let hit = x.wrapping_sub(ONE_BITS) & !x & HIGH_BITS;
        if hit != 0 {
            return Some(base + (hit.trailing_zeros() as usize >> 3));
        }
        base += 8;
    }
    rem.iter().position(|&b| b == NAME_OP).map(|rel| base + rel)
}

fn find_sleep_package<'a>(
    tables: impl IntoIterator<Item = &'a [u8]>,
    name: &[u8; 4],
) -> Result<SleepType, SleepError> {
    let mut found = None;
    for table in tables {
        let code = table.get(HEADER..).unwrap_or(&[]);
        let mut pos = 0usize;
        while let Some(at) = next_name_op(code, pos) {
            if let Some(next) = sleep_package_at(&code[at..], name) {
                if found.is_some_and(|earlier| earlier != next) {
                    return Err(SleepError::Ambiguous);
                }
                found = Some(next);
            }
            pos = at + 1;
        }
    }
    found.ok_or(SleepError::Missing)
}

fn sleep_package_at(code: &[u8], name: &[u8; 4]) -> Option<SleepType> {
    const NAME: u8 = 0x08;
    const ROOT: u8 = b'\\';
    const PACKAGE: u8 = 0x12;
    let code = code.strip_prefix(&[NAME])?;
    let code = code.strip_prefix(&[ROOT]).unwrap_or(code);
    let code = code.strip_prefix(name)?.strip_prefix(&[PACKAGE])?;
    let (len, len_bytes) = package_length(code)?;
    let body = code.get(len_bytes..len)?;
    let (&count, mut rest) = body.split_first()?;
    let mut next = || {
        let (value, size) = integer(rest)?;
        rest = &rest[size..];
        Some(value)
    };
    let (a, b) = match count {
        0 => return None,
        // The old form keeps both types in one number.
        1 => {
            let both = next()?;
            (both & 0xFF, both >> 8)
        }
        _ => (next()?, next()?),
    };
    let sleep_type = |value: u64| u8::try_from(value).ok().filter(|value| *value < 8);
    Some(SleepType {
        a: sleep_type(a)?,
        b: sleep_type(b)?,
    })
}

// The length counts its own bytes. The first byte holds the number of the bytes that follow.
pub(crate) fn package_length(code: &[u8]) -> Option<(usize, usize)> {
    let first = *code.first()?;
    let more = usize::from(first >> 6);
    if more == 0 {
        return Some((usize::from(first & 0x3F), 1));
    }
    let mut len = usize::from(first & 0x0F);
    for (i, byte) in code.get(1..=more)?.iter().enumerate() {
        len |= usize::from(*byte) << (4 + 8 * i);
    }
    Some((len, 1 + more))
}

pub(crate) fn integer(code: &[u8]) -> Option<(u64, usize)> {
    let bytes = match *code.first()? {
        0x00 => return Some((0, 1)),
        0x01 => return Some((1, 1)),
        0x0A => 1,
        0x0B => 2,
        0x0C => 4,
        0x0E => 8,
        _ => return None,
    };
    let raw = code.get(1..=bytes)?;
    Some((
        raw.iter()
            .rev()
            .fold(0, |value, byte| value << 8 | u64::from(*byte)),
        1 + bytes,
    ))
}

/// The two values for one control register: first the sleep type, then the same with the start bit.
/// The other bits keep their value.
pub fn sleep_writes(control: u16, sleep_type: u8) -> [u16; 2] {
    let kept = control & !(SLEEP_TYPE | SLEEP_ENABLE);
    let ready = kept | (u16::from(sleep_type) << 10 & SLEEP_TYPE);
    [ready, ready | SLEEP_ENABLE]
}

/// Builds the complete PM1 status-clear and PM1a/PM1b `SLP_TYP | SLP_EN` write sequence for S3.
pub fn build_s3_writes(
    ports: PowerPorts,
    sleep: SleepType,
    cur_pm1a: u16,
    cur_pm1b: u16,
) -> S3SleepWrites {
    let [prep_a, trig_a] = sleep_writes(cur_pm1a, sleep.a);
    let pm1b = ports.control_b.map(|port| {
        let [prepare, trigger] = sleep_writes(cur_pm1b, sleep.b);
        SleepRegisterWrites {
            port,
            prepare,
            trigger,
        }
    });
    S3SleepWrites {
        clear_status_a: ports.status_a,
        clear_status_b: ports.status_b,
        pm1a: SleepRegisterWrites {
            port: ports.control_a,
            prepare: prep_a,
            trigger: trig_a,
        },
        pm1b,
    }
}

#[inline]
fn set_trampoline_bit_range(words: &mut [u64; 3], start_bit: usize, end_bit: usize) {
    for (word_idx, word) in words.iter_mut().enumerate() {
        let w_lo = word_idx * 64;
        let w_hi = w_lo + 64;
        let s = start_bit.max(w_lo);
        let e = end_bit.min(w_hi);
        if s < e {
            let count = e - s;
            let mask = if count == 64 {
                u64::MAX
            } else {
                ((1u64 << count) - 1) << (s - w_lo)
            };
            *word |= mask;
        }
    }
}

/// Selects a 4 KiB-aligned low-memory physical page in `[0x1000, 0x9E000]` for the S3 waking
/// trampoline from UEFI memory map entries `(start, len, preferred_usable)`.
///
/// Prefers `0x9000` (immediately above the AP startup trampoline at `0x8000`) when it lies wholly
/// inside a usable region and is not listed in `forbidden_pages`; otherwise scans usable regions
/// first and reclaimable regions second while skipping every page in `forbidden_pages`.
pub fn select_trampoline_page(
    regions: &[(u64, u64, bool)],
    forbidden_pages: &[u64],
) -> Option<u32> {
    const PAGE: u64 = 0x1000;
    const PREFERRED: u64 = 0x9000;
    const PREFERRED_BIT: usize = ((PREFERRED - PAGE) >> 12) as usize;
    const MAX_END: u64 = (TRAMPOLINE_MAX_PAGE as u64) + PAGE;

    let mut forbidden = [0u64; 3];
    for &f in forbidden_pages {
        let page = f & !0xFFF;
        if (PAGE..MAX_END).contains(&page) {
            let bit = ((page - PAGE) >> 12) as usize;
            forbidden[bit >> 6] |= 1u64 << (bit & 63);
        }
    }

    let mut usable = [0u64; 3];
    let mut reclaim = [0u64; 3];
    for &(start, len, preferred) in regions {
        if start > u64::from(TRAMPOLINE_MAX_PAGE) {
            continue;
        }
        let end = start.saturating_add(len);
        let lo = start.max(PAGE);
        let hi = end.min(MAX_END);
        let first_page = (lo + (PAGE - 1)) & !(PAGE - 1);
        let end_page = hi & !(PAGE - 1);
        if first_page >= end_page {
            continue;
        }
        let b0 = ((first_page - PAGE) >> 12) as usize;
        let b1 = ((end_page - PAGE) >> 12) as usize;
        let target = if preferred { &mut usable } else { &mut reclaim };
        set_trampoline_bit_range(target, b0, b1);
    }

    for tier in [usable, reclaim] {
        let avail = [
            tier[0] & !forbidden[0],
            tier[1] & !forbidden[1],
            tier[2] & !forbidden[2],
        ];
        if (avail[0] & (1u64 << PREFERRED_BIT)) != 0 {
            return Some(PREFERRED as u32);
        }
        for (word_idx, &w) in avail.iter().enumerate() {
            if w != 0 {
                let bit = word_idx * 64 + w.trailing_zeros() as usize;
                return Some((((bit as u64) + 1) * PAGE) as u32);
            }
        }
    }
    None
}

// Machine-verified 16-bit real-mode -> 32-bit protected-mode -> 64-bit long-mode S3 waking
// trampoline template assembled with base=0x9000 and state=0x9100. Relocated for any 4 KiB-aligned
// low-memory base in [0x1000, 0x9E000] by `build_s3_trampoline`.
const S3_TRAMPOLINE_TEMPLATE: [u8; S3_TRAMPOLINE_LEN] = [
    // 0x00 (.code16): cli; cld; mov ax, (BASE >> 4); mov ds/es/ss, ax
    0xFA, 0xFC, 0xB8, 0x00, 0x09, 0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0,
    // 0x0B: mov dword ptr [0x01BC], 1  (S3WakeState.woke_flag = 1)
    0x66, 0xC7, 0x06, 0xBC, 0x01, 0x01, 0x00, 0x00, 0x00,
    // 0x14: Fast A20 enable via port 0x92 if bit 1 clear (masking bit 0 reset)
    0xE4, 0x92, 0xA8, 0x02, 0x75, 0x06, 0x0C, 0x02, 0x24, 0xFE, 0xE6, 0x92,
    // 0x20: data32 lgdt [0x00C0]
    0x66, 0x0F, 0x01, 0x16, 0xC0, 0x00,
    // 0x26: mov eax, cr0; or eax, 1; mov cr0, eax  (CR0.PE)
    0x0F, 0x20, 0xC0, 0x66, 0x83, 0xC8, 0x01, 0x0F, 0x22, 0xC0,
    // 0x30: ljmpl 0x0008:(BASE + 0x38)
    0x66, 0xEA, 0x38, 0x90, 0x00, 0x00, 0x08, 0x00,
    // 0x38 (.code32): mov eax, 0x10; mov ds/es/ss/fs/gs, eax
    0xB8, 0x10, 0x00, 0x00, 0x00, 0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0, 0x8E, 0xE0, 0x8E, 0xE8,
    // 0x47: mov eax, cr4; or eax, 0x20; mov cr4, eax  (CR4.PAE)
    0x0F, 0x20, 0xE0, 0x83, 0xC8, 0x20, 0x0F, 0x22, 0xE0,
    // 0x50: mov eax, dword ptr [STATE + 0x00]; mov cr3, eax  (PML4)
    0xA1, 0x00, 0x91, 0x00, 0x00, 0x0F, 0x22, 0xD8,
    // 0x58: rdmsr(IA32_EFER); merge saved (SCE|LME|NXE) | LME; wrmsr
    0xB9, 0x80, 0x00, 0x00, 0xC0, 0x0F, 0x32, 0x8B, 0x1D, 0x18, 0x91, 0x00, 0x00, 0x81, 0xE3, 0x01,
    0x09, 0x00, 0x00, 0x81, 0xCB, 0x00, 0x01, 0x00, 0x00, 0x09, 0xD8, 0x0F, 0x30,
    // 0x75: mov eax, cr0; or eax, 0x80000000; mov cr0, eax  (CR0.PG)
    0x0F, 0x20, 0xC0, 0x0D, 0x00, 0x00, 0x00, 0x80, 0x0F, 0x22, 0xC0,
    // 0x80: ljmp 0x0018:(BASE + 0x87)
    0xEA, 0x87, 0x90, 0x00, 0x00, 0x18, 0x00,
    // 0x87 (.code64): mov eax, 0x10; mov ds/es/ss, eax
    0xB8, 0x10, 0x00, 0x00, 0x00, 0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0,
    // 0x92: mov edi, STATE; mov rax, qword ptr [rdi + 0x20]; jmp rax
    0xBF, 0x00, 0x91, 0x00, 0x00, 0x48, 0x8B, 0x47, 0x20, 0xFF, 0xE0,
    // 0x9D (.balign 8 padding)
    0x00, 0x00, 0x00,
    // 0xA0 (__s3_gdt): null, 32-bit code (0x08), data (0x10), 64-bit code (0x18)
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x9A, 0xCF, 0x00,
    0xFF, 0xFF, 0x00, 0x00, 0x00, 0x92, 0xCF, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x9A, 0xAF, 0x00,
    // 0xC0 (__s3_gdt_desc): limit=31, base=(BASE + 0xA0)
    0x1F, 0x00, 0xA0, 0x90, 0x00, 0x00,
];

/// Builds the relocated 16-bit -> 32-bit -> 64-bit S3 waking trampoline for a 4 KiB-aligned
/// physical page `base_phys` in `[0x1000, 0x9E000]`.
pub fn build_s3_trampoline(base_phys: u32) -> Option<[u8; S3_TRAMPOLINE_LEN]> {
    if (base_phys & 0xFFF) != 0 || !(0x1000..=TRAMPOLINE_MAX_PAGE).contains(&base_phys) {
        return None;
    }
    const PM32_OFF: u32 = 0x38;
    const LM64_OFF: u32 = 0x87;
    const GDT_OFF: u32 = 0xA0;
    const EFER_FIELD_OFF: u32 = 0x18;

    let mut out = S3_TRAMPOLINE_TEMPLATE;
    let seg = (base_phys >> 4) as u16;
    let state_phys = base_phys + S3_WAKE_STATE_OFFSET;

    out[0x03..0x05].copy_from_slice(&seg.to_le_bytes());
    out[0x32..0x36].copy_from_slice(&(base_phys + PM32_OFF).to_le_bytes());
    out[0x51..0x55].copy_from_slice(&state_phys.to_le_bytes());
    out[0x61..0x65].copy_from_slice(&(state_phys + EFER_FIELD_OFF).to_le_bytes());
    out[0x81..0x85].copy_from_slice(&(base_phys + LM64_OFF).to_le_bytes());
    out[0x93..0x97].copy_from_slice(&state_phys.to_le_bytes());
    out[0xC2..0xC6].copy_from_slice(&(base_phys + GDT_OFF).to_le_bytes());
    Some(out)
}

/// PCI Command bit 0: I/O Space response enable.
pub const PCI_CMD_IO_SPACE: u16 = 1 << 0;
/// PCI Command bit 1: Memory Space response enable.
pub const PCI_CMD_MEMORY_SPACE: u16 = 1 << 1;
/// PCI Command bit 2: Bus Master DMA enable.
pub const PCI_CMD_BUS_MASTER: u16 = 1 << 2;
/// PCI Capability ID for Power Management (`PMCAP`).
pub const PCI_CAP_ID_PM: u8 = 0x01;
/// PCI Header Type 0 (standard endpoint).
pub const PCI_HEADER_ENDPOINT: u8 = 0x00;
/// PCI Header Type 1 (PCI-to-PCI / PCIe bridge).
pub const PCI_HEADER_BRIDGE: u8 = 0x01;

/// Saved PCI/PCIe standard configuration header state for restoring BARs, bridge windows,
/// interrupt routing, and power state across ACPI S3 deep sleep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciS3DeviceState {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub header_type: u8,
    pub class: u8,
    pub subclass: u8,
    pub vendor_device: u32,
    pub command: u16,
    pub cache_latency: u16,
    /// Config dwords `0x10..=0x30` (indices `0..6` = `BAR0..=BAR5` on endpoints; all `0..9` =
    /// `BAR0..=BAR1`, bus numbers, I/O/memory/prefetchable windows on bridges).
    pub regs_10_to_30: [u32; 9],
    /// Config dword `0x3C` (low byte = interrupt line; upper 16 bits = bridge control on Type 1).
    pub intr_line_bridge_ctrl: u32,
    /// PCI Power Management capability offset (`cap_id == 0x01`), if advertised.
    pub pm_cap_offset: Option<u8>,
}

impl PciS3DeviceState {
    /// Returns `true` when a PCI function's config space should be saved and restored across S3.
    ///
    /// Host bridges (`06:00`), ISA/LPC bridges (`06:01`), unpopulated slots, and non-standard
    /// header types (`> 1`) are excluded so firmware-owned chipset/SMRAM/ACPI state is untouched.
    #[inline]
    pub const fn should_save(vendor_device: u32, header_type: u8, class: u8, subclass: u8) -> bool {
        if vendor_device == 0 || vendor_device == u32::MAX {
            return false;
        }
        let kind = header_type & 0x7F;
        if kind != PCI_HEADER_ENDPOINT && kind != PCI_HEADER_BRIDGE {
            return false;
        }
        !(class == 0x06 && (subclass == 0x00 || subclass == 0x01))
    }

    /// Returns `true` when this saved function is a PCI-to-PCI / PCIe bridge (Header Type 1).
    #[inline]
    pub const fn is_bridge(&self) -> bool {
        (self.header_type & 0x7F) == PCI_HEADER_BRIDGE
    }

    /// Masks I/O, Memory, and Bus Master decoding bits off `cur_cmd` before reprogramming BARs
    /// or bridge windows so no transient address overlap occurs.
    #[inline]
    pub const fn disable_decode_command(cur_cmd: u16) -> u16 {
        cur_cmd & !(PCI_CMD_IO_SPACE | PCI_CMD_MEMORY_SPACE | PCI_CMD_BUS_MASTER)
    }

    /// Computes the PCI Command value to write after restoring BARs/windows on S3 resume.
    ///
    /// Bridges restore their full pre-sleep command (routing downstream buses), while endpoints
    /// keep `BUS_MASTER` cleared so no device can issue DMA before its driver re-arms its rings.
    #[inline]
    pub const fn restore_command(&self) -> u16 {
        if self.is_bridge() {
            self.command
        } else {
            self.command & !PCI_CMD_BUS_MASTER
        }
    }

    /// Returns the updated `PMCSR` value forcing power state `D0` when the device woke in
    /// `D1`/`D2`/`D3hot`, or `None` when already in `D0`.
    #[inline]
    pub const fn pmcsr_wake_d0(pmcsr: u16) -> Option<u16> {
        if (pmcsr & 0x0003) != 0 {
            Some(pmcsr & !0x0003)
        } else {
            None
        }
    }
}

/// Resolved kernel action for a hardware ACPI button or laptop lid event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardwareButtonAction {
    /// Ignore the event (for example power button while locked, or lid in AC clamshell mode).
    None,
    /// Open the confirmation dialog to shut down the computer.
    AskPowerOff,
    /// Enter ACPI S3 deep sleep (locking first when a password is set).
    SleepS3,
    /// Lock the desktop and blank the internal display without entering S3.
    LockAndBlank,
}

/// Routes a hardware ACPI [`crate::acpi_events::Event`] against lock-screen state and evaluated
/// [`crate::battery_power_policy::LidAction`].
#[inline]
pub const fn route_hardware_button_event(
    event: crate::acpi_events::Event,
    locked: bool,
    lid_action: crate::battery_power_policy::LidAction,
) -> HardwareButtonAction {
    use crate::acpi_events::Event;
    use crate::battery_power_policy::LidAction;

    match event {
        Event::PowerButton => {
            if locked {
                HardwareButtonAction::None
            } else {
                HardwareButtonAction::AskPowerOff
            }
        }
        Event::SleepButton => HardwareButtonAction::SleepS3,
        Event::Lid => match lid_action {
            LidAction::SuspendS3 => HardwareButtonAction::SleepS3,
            LidAction::LockAndBlankInternal => HardwareButtonAction::LockAndBlank,
            LidAction::PowerOff => {
                if locked {
                    HardwareButtonAction::LockAndBlank
                } else {
                    HardwareButtonAction::AskPowerOff
                }
            }
            LidAction::ClamshellKeepAwake | LidAction::Ignore => HardwareButtonAction::None,
        },
        Event::Brighter | Event::Darker => HardwareButtonAction::None,
    }
}
