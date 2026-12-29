//! What a container of Windows gets from CranOS before Windows starts (#415 point 102).
//!
//! Windows starts without its desktop: the agent of CranOS is the program that Windows opens after the
//! sign-in. The agent lies on a small disk that CranOS makes itself, so it always fits this CranOS. The
//! settings go into the changed blocks of the container. The installed Windows stays as it is.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;
use crate::openai_sse::push_u64_dec;
use crate::registry::{File, Registry, Value};

/// What the person reads about the changes, on the page of the containers.
pub const CHANGES: &str = "In a container CranOS opens its own agent in place of the Windows desktop, adds the service \
    “CranOS” for the clock and stops automatic updates and scheduled maintenance. The installed Windows stays as it is.";

/// The most processors of a Windows container.
pub const MOST_PROCESSORS: usize = 4;
/// The number of processors when nobody chose one. In the emulator two busy threads of Windows did 2.4 times the work
/// with two. On a laptop the start of a small program showed no lasting difference, also beside the model.
pub const DEFAULT_PROCESSORS: usize = 2;

/// A computer with fewer cores for guests gives Windows one processor. In the emulator a second one gave no gain
/// beside the model when the guests had two cores.
pub const CORES_FOR_MORE: usize = 4;

/// Appends the single-processor explanation into `out` without clearing `out`.
///
/// Returns `true` when `wanted > 1 && cores < CORES_FOR_MORE` and text was appended.
pub fn append_too_few_cores_into(wanted: usize, cores: usize, out: &mut String) -> bool {
    if !(wanted > 1 && cores < CORES_FOR_MORE) {
        return false;
    }
    out.reserve(96);
    out.push_str("this computer has ");
    match cores {
        0 => out.push_str("no core"),
        1 => out.push_str("one core"),
        n => {
            push_u64_dec(out, n as u64);
            out.push_str(" cores");
        }
    }
    out.push_str(" for containers, so Windows gets one processor and not ");
    push_u64_dec(out, wanted as u64);
    true
}

/// Clears `out` and writes the single-processor explanation if applicable.
#[inline]
pub fn write_too_few_cores_into(wanted: usize, cores: usize, out: &mut String) -> bool {
    out.clear();
    append_too_few_cores_into(wanted, cores, out)
}

/// Why Windows gets one processor and not the `wanted` ones. `cores`: how many cores of this computer can run a guest.
pub fn too_few_cores(wanted: usize, cores: usize) -> Option<String> {
    if !(wanted > 1 && cores < CORES_FOR_MORE) {
        return None;
    }
    let mut out = String::with_capacity(96);
    append_too_few_cores_into(wanted, cores, &mut out);
    Some(out)
}

/// What the person reads about the number of processors, on the same page.
pub const PROCESSORS: &str = "The number counts for all Windows programs. More processors help programs with several busy \
    threads and shortened Windows starts on multi-core hardware. In the emulator Windows at rest used more of the computer with more processors.";

// The name of the partition with the agent. Windows keeps a drive letter for it.
const PARTITION: [u8; 16] = *b"CranOS WinAgent1";
const DISK: [u8; 16] = *b"CranOS WinAgent0";
// A partition with data, EBD0A0A2-B9E5-4433-87C0-68B6B72699C7.
const DATA_PARTITION: [u8; 16] = [
    0xA2, 0xA0, 0xD0, 0xEB, 0xE5, 0xB9, 0x33, 0x44, 0x87, 0xC0, 0x68, 0xB6, 0xB7, 0x26, 0x99, 0xC7,
];
const SECTOR: usize = 512;
const START: usize = 64;
const ENTRIES: usize = 128;
const FILE: &[u8; 11] = b"CRANOS  EXE";

fn put(to: &mut [u8], at: usize, bytes: &[u8]) {
    to[at..at + bytes.len()].copy_from_slice(bytes);
}

/// Finds the moment to store a started Windows. After the sign-in Windows still reads its disk and starts
/// services. A copy from this time would repeat the rest of this work in each container. When a person waits
/// for a program, CranOS stores Windows as soon as its clock service works after the sign-in. A copy without
/// the service would open programs with the time of the copy.
pub struct Preparation {
    begin_ns: u64,
    ready_ns: Option<u64>,
    // The time and the counts at the last look.
    last: (u64, Work),
    // The last look at which Windows had done something.
    worked_ns: u64,
    quiet_looks: u32,
}

/// What Windows did since its start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// The requests to the disks.
    pub requests: u64,
    /// The halts of all processors.
    pub halts: u64,
    /// How often the last processor with work halted. With one processor this is the number of its halts.
    pub all_rest: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    Wait,
    /// `quiet`: Windows ended the work after its start. An early copy for a waiting person repeats the rest of
    /// this work in each container, so CranOS makes another one later.
    Store {
        quiet: bool,
    },
    /// The agent does not come. The sign-in can wait for a password.
    GiveUp,
    /// Windows does nothing more, and its agent does not answer.
    StandsStill,
}

impl Preparation {
    const LOOK_NS: u64 = 1_000_000_000;
    const QUIET_LOOKS: u32 = 5;
    // In one second.
    const FEW_REQUESTS: u64 = 50;
    // Windows wakes for each tick of its clock, so a processor without work halts often.
    const MANY_HALTS: u64 = 20;
    /// Some computers always work. Then CranOS stores Windows this long after the sign-in.
    pub const LONGEST_WORK_NS: u64 = 900_000_000_000;
    pub const LONGEST_START_NS: u64 = 1_200_000_000_000;
    /// A Windows without work halts at each tick of its clock, and a Windows with work reads its disk. One that
    /// does neither for this time does not go on.
    pub const LONGEST_STILL_NS: u64 = 60_000_000_000;
    // The clock service asks for the time once in a second. Windows can restart itself before the sign-in, so
    // an older question says nothing about the service.
    const CLOCK_NS: u64 = 5_000_000_000;
    /// Windows can refuse the clock service. Programs still open then.
    pub const LONGEST_CLOCK_NS: u64 = 120_000_000_000;

    /// `false` also when CranOS stores Windows only because it waited too long for the service.
    pub fn clock_works(&self, now_ns: u64, asked_ns: u64) -> bool {
        asked_ns > self.begin_ns && now_ns.saturating_sub(asked_ns) < Self::CLOCK_NS
    }

    pub fn new(now_ns: u64) -> Self {
        Self {
            begin_ns: now_ns,
            ready_ns: None,
            last: (now_ns, Work::default()),
            worked_ns: now_ns,
            quiet_looks: 0,
        }
    }

    /// Windows stood still for this time, so it could not work.
    pub fn stood_still(&mut self, passed_ns: u64) {
        self.begin_ns += passed_ns;
        self.last.0 += passed_ns;
        self.worked_ns += passed_ns;
        self.ready_ns = self.ready_ns.map(|since| since + passed_ns);
    }

    /// Before this time only the guest or a waiting program changes the answer of [`Self::look`].
    pub fn next_look_ns(&self) -> u64 {
        self.last.0 + Self::LOOK_NS
    }

    /// `ready`: a program could open now. `asked_ns`: the last time at which the clock service asked for the
    /// time, 0 before the first question. `wanted`: a program waits for the copy.
    pub fn look(
        &mut self,
        now_ns: u64,
        ready: bool,
        asked_ns: u64,
        wanted: bool,
        work: Work,
    ) -> Next {
        let clock = self.clock_works(now_ns, asked_ns)
            || self
                .ready_ns
                .is_some_and(|since| now_ns - since > Self::LONGEST_CLOCK_NS);
        if ready && clock && wanted {
            return Next::Store { quiet: false };
        }
        let (then_ns, old) = self.last;
        if now_ns.saturating_sub(then_ns) < Self::LOOK_NS {
            return Next::Wait;
        }
        self.last = (now_ns, work);
        if ready || work != old {
            self.worked_ns = now_ns;
        }
        if !ready {
            self.ready_ns = None;
            self.quiet_looks = 0;
            if now_ns - self.worked_ns > Self::LONGEST_STILL_NS {
                return Next::StandsStill;
            }
            let too_long = now_ns - self.begin_ns > Self::LONGEST_START_NS;
            return if too_long { Next::GiveUp } else { Next::Wait };
        }
        // The time between two looks can be longer than a second when the desktop has work.
        let in_a_second = |count: u64| count.saturating_mul(Self::LOOK_NS) / (now_ns - then_ns);
        let quiet = in_a_second(work.requests.saturating_sub(old.requests)) < Self::FEW_REQUESTS
            && in_a_second(work.all_rest.saturating_sub(old.all_rest)) > Self::MANY_HALTS;
        self.quiet_looks = if quiet { self.quiet_looks + 1 } else { 0 };
        let worked_ns = now_ns - *self.ready_ns.get_or_insert(now_ns);
        if (clock && self.quiet_looks >= Self::QUIET_LOOKS) || worked_ns > Self::LONGEST_WORK_NS {
            return Next::Store { quiet: true };
        }
        Next::Wait
    }
}

/// Lets the start of a program go before the preparation of Windows. Both use the processor of the desktop.
#[derive(Default)]
pub struct GiveWay {
    since_ns: Option<u64>,
}

impl GiveWay {
    /// A program can show its first window late or never.
    pub const LONGEST_NS: u64 = 30_000_000_000;

    /// Returns true while Windows stands still. `starts`: a program of the person has no window yet.
    pub fn waits(&mut self, now_ns: u64, starts: bool) -> bool {
        if !starts {
            self.since_ns = None;
            return false;
        }
        now_ns - *self.since_ns.get_or_insert(now_ns) < Self::LONGEST_NS
    }
}

fn push_ascii_char(buf: &mut [u8], pos: usize, ch: char) -> usize {
    let mut enc = [0u8; 4];
    let s = ch.encode_utf8(&mut enc).as_bytes();
    buf[pos..pos + s.len()].copy_from_slice(s);
    pos + s.len()
}

fn push_u32_min3(buf: &mut [u8], pos: usize, n: u32) -> usize {
    if n < 1000 {
        buf[pos] = b'0' + ((n / 100) % 10) as u8;
        buf[pos + 1] = b'0' + ((n / 10) % 10) as u8;
        buf[pos + 2] = b'0' + (n % 10) as u8;
        return pos + 3;
    }
    let mut digits = [0u8; 10];
    let mut len = 0usize;
    let mut rem = n;
    while rem > 0 {
        digits[len] = b'0' + (rem % 10) as u8;
        rem /= 10;
        len += 1;
    }
    for i in 0..len {
        buf[pos + i] = digits[len - 1 - i];
    }
    pos + len
}

/// Writes the FAT16 agent disk image directly into `out`, reusing existing vector capacity
/// with zero heap allocations once sized.
pub fn agent_disk_into(agent: &[u8], out: &mut Vec<u8>) {
    let file_sectors = agent.len().div_ceil(SECTOR);
    // A file system with fewer blocks is no FAT16.
    let blocks = (file_sectors + 1024).max(4200);
    let fat = ((blocks + 2) * 2).div_ceil(SECTOR);
    let data = 1 + 2 * fat + 32;
    let size = data + blocks;
    let last = START + size - 1;
    let sectors = (last + 1 + ENTRIES * 128 / SECTOR + 1).next_multiple_of(8);
    let total_bytes = sectors * SECTOR;
    if out.capacity() < total_bytes {
        *out = vec![0u8; total_bytes];
    } else {
        out.clear();
        out.resize(total_bytes, 0);
    }

    // The table of the partitions, once at each end of the disk.
    out[446 + 4] = 0xEE;
    put(out, 446 + 8, &1u32.to_le_bytes());
    put(out, 446 + 12, &(sectors as u32 - 1).to_le_bytes());
    put(out, 510, &[0x55, 0xAA]);

    let entries_bytes = ENTRIES * 128;
    let primary_table_off = 2 * SECTOR;
    {
        let entries = &mut out[primary_table_off..primary_table_off + entries_bytes];
        put(entries, 0, &DATA_PARTITION);
        put(entries, 16, &PARTITION);
        put(entries, 32, &(START as u64).to_le_bytes());
        put(entries, 40, &(last as u64).to_le_bytes());
        // Read only: the service of the system starts from here, so no program of the person may change it.
        put(entries, 48, &(1u64 << 60).to_le_bytes());
    }
    let entries_crc = crc32_ieee(&out[primary_table_off..primary_table_off + entries_bytes]);

    let back = sectors - 1;
    let backup_table = back - entries_bytes / SECTOR;
    out.copy_within(
        primary_table_off..primary_table_off + entries_bytes,
        backup_table * SECTOR,
    );

    for (here, other, table) in [(1, back, 2), (back, 1, backup_table)] {
        let mut head = [0; 92];
        put(&mut head, 0, b"EFI PART\0\0\x01\0");
        put(&mut head, 12, &92u32.to_le_bytes());
        put(&mut head, 24, &(here as u64).to_le_bytes());
        put(&mut head, 32, &(other as u64).to_le_bytes());
        put(&mut head, 40, &(START as u64).to_le_bytes());
        put(&mut head, 48, &(last as u64).to_le_bytes());
        put(&mut head, 56, &DISK);
        put(&mut head, 72, &(table as u64).to_le_bytes());
        put(&mut head, 80, &(ENTRIES as u32).to_le_bytes());
        put(&mut head, 84, &128u32.to_le_bytes());
        put(&mut head, 88, &entries_crc.to_le_bytes());
        let sum = crc32_ieee(&head);
        put(&mut head, 16, &sum.to_le_bytes());
        put(out, here * SECTOR, &head);
    }

    let volume = &mut out[START * SECTOR..];
    put(volume, 0, b"\xEB\x3C\x90MSDOS5.0");
    put(volume, 11, &(SECTOR as u16).to_le_bytes());
    // Blocks of one sector, one sector before the first of two tables, 512 names in the folder.
    put(volume, 13, &[1, 1, 0, 2, 0, 2]);
    volume[21] = 0xF8;
    put(volume, 22, &(fat as u16).to_le_bytes());
    put(volume, 24, &[63, 0, 255, 0]);
    put(volume, 28, &(START as u32).to_le_bytes());
    put(volume, 32, &(size as u32).to_le_bytes());
    put(volume, 36, &[0x80, 0, 0x29]);
    put(volume, 39, &crc32_ieee(agent).to_le_bytes());
    put(volume, 43, b"CRANOS     FAT16   ");
    put(volume, 510, &[0x55, 0xAA]);
    for table in [1, 1 + fat] {
        let table = &mut volume[table * SECTOR..];
        put(table, 0, &[0xF8, 0xFF, 0xFF, 0xFF]);
        for block in 0..file_sectors {
            let next = if block + 1 == file_sectors {
                0xFFFF
            } else {
                block as u16 + 3
            };
            put(table, (block + 2) * 2, &next.to_le_bytes());
        }
    }
    let folder = &mut volume[(1 + 2 * fat) * SECTOR..];
    put(folder, 0, b"CRANOS     \x08");
    put(folder, 32, FILE);
    // Read only, and a day that every system accepts.
    folder[32 + 11] = 1;
    put(folder, 32 + 24, &0x5A21u16.to_le_bytes());
    if file_sectors > 0 {
        put(folder, 32 + 26, &2u16.to_le_bytes());
    }
    put(folder, 32 + 28, &(agent.len() as u32).to_le_bytes());
    put(volume, data * SECTOR, agent);
}

/// A disk with one FAT16 partition and the agent in it.
pub fn agent_disk(agent: &[u8]) -> Vec<u8> {
    let mut disk = Vec::new();
    agent_disk_into(agent, &mut disk);
    disk
}

/// Gives the disk of the agent a drive letter that this Windows does not use. The letter comes back.
pub fn give_letter<F: File>(system: &mut Registry<F>) -> Result<char, &'static str> {
    let key = system.find_or_create("MountedDevices")?;
    let used = system.names(key)?;
    let mut dos_buf = *b"\\DosDevices\\D:";
    let letter = ('D'..='Z')
        .rev()
        .find(|&letter| {
            dos_buf[12] = letter as u8;
            let name = core::str::from_utf8(&dos_buf).unwrap_or("");
            !used.iter().any(|one| one.eq_ignore_ascii_case(name))
        })
        .ok_or("this Windows uses all drive letters")?;
    dos_buf[12] = letter as u8;
    let name = core::str::from_utf8(&dos_buf).map_err(|_| "invalid drive letter")?;
    let mut place = [0u8; 24];
    place[..8].copy_from_slice(b"DMIO:ID:");
    place[8..24].copy_from_slice(&PARTITION);
    system.set(key, name, &Value::Bytes(&place))?;
    Ok(letter)
}

/// Keeps the clock right. Windows reads the clock of the computer as UTC, so its own time zone can differ
/// from the zone of CranOS. The service corrects the time of a copy, see
/// `tools/cranos-win-agent/src/clock.rs`.
pub fn set_clock<F: File>(system: &mut Registry<F>, letter: char) -> Result<(), &'static str> {
    const NO_SETS: &str = "this Windows has no settings for its services";
    let select = system.find("Select")?.ok_or(NO_SETS)?;
    let (4, current) = system.get(select, "Current")?.ok_or(NO_SETS)? else {
        return Err(NO_SETS);
    };
    let current = u32::from_le_bytes(current.try_into().map_err(|_| NO_SETS)?);

    let mut path_buf = [0u8; 64];
    let prefix = b"ControlSet";
    path_buf[..prefix.len()].copy_from_slice(prefix);
    let prefix_len = push_u32_min3(&mut path_buf, prefix.len(), current);

    const SERVICES_SUFFIX: &[u8] = b"\\Services";
    path_buf[prefix_len..prefix_len + SERVICES_SUFFIX.len()].copy_from_slice(SERVICES_SUFFIX);
    let services_path = core::str::from_utf8(&path_buf[..prefix_len + SERVICES_SUFFIX.len()])
        .map_err(|_| NO_SETS)?;
    system.find(services_path)?.ok_or(NO_SETS)?;

    const TZ_SUFFIX: &[u8] = b"\\Control\\TimeZoneInformation";
    path_buf[prefix_len..prefix_len + TZ_SUFFIX.len()].copy_from_slice(TZ_SUFFIX);
    let tz_path =
        core::str::from_utf8(&path_buf[..prefix_len + TZ_SUFFIX.len()]).map_err(|_| NO_SETS)?;
    let key = system.find_or_create(tz_path)?;
    system.set(key, "RealTimeIsUniversal", &Value::Number(1))?;

    const CRANOS_SUFFIX: &[u8] = b"\\Services\\CranOS";
    path_buf[prefix_len..prefix_len + CRANOS_SUFFIX.len()].copy_from_slice(CRANOS_SUFFIX);
    let cranos_path =
        core::str::from_utf8(&path_buf[..prefix_len + CRANOS_SUFFIX.len()]).map_err(|_| NO_SETS)?;
    let key = system.find_or_create(cranos_path)?;
    // A process of its own that starts with Windows. Windows goes on when it does not start.
    for (name, number) in [("Type", 0x10), ("Start", 2), ("ErrorControl", 0)] {
        system.set(key, name, &Value::Number(number))?;
    }
    let mut cmd_buf = [0u8; 28];
    let pos = push_ascii_char(&mut cmd_buf, 0, letter);
    const CMD_TAIL: &[u8] = b":\\CRANOS.EXE --service";
    cmd_buf[pos..pos + CMD_TAIL.len()].copy_from_slice(CMD_TAIL);
    let cmd = core::str::from_utf8(&cmd_buf[..pos + CMD_TAIL.len()]).map_err(|_| NO_SETS)?;
    system.set(key, "ImagePath", &Value::Command(cmd))?;
    system.set(key, "ObjectName", &Value::Text("LocalSystem"))
}

/// Opens the agent after the sign-in instead of the desktop, and changes no installed program.
pub fn set_programs<F: File>(software: &mut Registry<F>, letter: char) -> Result<(), &'static str> {
    let key = software
        .find(r"Microsoft\Windows NT\CurrentVersion\Winlogon")?
        .ok_or("this Windows has no sign-in")?;
    let mut shell_buf = [0u8; 16];
    let pos = push_ascii_char(&mut shell_buf, 0, letter);
    const SHELL_TAIL: &[u8] = b":\\CRANOS.EXE";
    shell_buf[pos..pos + SHELL_TAIL.len()].copy_from_slice(SHELL_TAIL);
    let shell = core::str::from_utf8(&shell_buf[..pos + SHELL_TAIL.len()])
        .map_err(|_| "invalid drive letter")?;
    software.set(key, "Shell", &Value::Text(shell))?;
    // Windows cannot keep an update or scheduled maintenance work in a container.
    // See "The stored Windows" in docs/windows.md.
    let key = software.find_or_create(r"Policies\Microsoft\Windows\WindowsUpdate\AU")?;
    software.set(key, "NoAutoUpdate", &Value::Number(1))?;
    let key =
        software.find_or_create(r"Microsoft\Windows NT\CurrentVersion\Schedule\Maintenance")?;
    software.set(key, "MaintenanceDisabled", &Value::Number(1))
}

/// Where the settings lie on the partition of Windows.
pub const SOFTWARE: &str = "Windows/System32/config/SOFTWARE";
pub const SYSTEM: &str = "Windows/System32/config/SYSTEM";

/// Appends the partition start offsets (in bytes) into `out` while reusing its vector capacity.
pub fn partitions_into(
    mut read: impl FnMut(u64, &mut [u8; SECTOR]) -> bool,
    out: &mut Vec<u64>,
) -> Result<(), String> {
    out.clear();
    let mut sector = [0; SECTOR];
    let word = |sector: &[u8; SECTOR], at: usize| {
        u32::from_le_bytes(core::array::from_fn(|i| sector[at + i]))
    };
    if !read(1, &mut sector) || &sector[..8] != b"EFI PART" {
        return Err(String::from("the disk has no table of partitions"));
    }
    let table = u64::from(word(&sector, 72));
    let (count, size) = (
        word(&sector, 80).min(256) as usize,
        word(&sector, 84) as usize,
    );
    if size != 128 {
        return Err(String::from("the table of partitions has an unknown form"));
    }
    for at in 0..count.div_ceil(4) {
        if !read(table + at as u64, &mut sector) {
            return Err(String::from("the table of partitions is damaged"));
        }
        for entry in sector
            .as_chunks::<128>()
            .0
            .iter()
            .filter(|entry| entry[..16] != [0; 16])
        {
            out.push(u64::from_le_bytes(core::array::from_fn(|i| entry[32 + i])) * SECTOR as u64);
        }
    }
    Ok(())
}

/// The starts of the partitions on a disk, in bytes. `read` gives one sector.
pub fn partitions(read: impl FnMut(u64, &mut [u8; SECTOR]) -> bool) -> Result<Vec<u64>, String> {
    let mut found = Vec::new();
    partitions_into(read, &mut found)?;
    Ok(found)
}

#[cfg(test)]
use alloc::format;

#[cfg(test)]
#[path = "tests/windows_container_tests.rs"]
mod tests;
