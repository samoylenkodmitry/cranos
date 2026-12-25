//! What a container of Windows gets from CranOS before Windows starts (#415 point 102).
//!
//! Windows starts without its desktop: the agent of CranOS is the program that Windows opens after the
//! sign-in. The agent lies on a small disk that CranOS makes itself, so it always fits this CranOS. The
//! settings go into the changed blocks of the container. The installed Windows stays as it is.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;
use crate::registry::{File, Registry, Value};

/// What the person reads about the changes, on the page of the containers.
pub const CHANGES: &str = "In a container CranOS opens its own agent in place of the Windows desktop, adds the service \
    “CranOS” for the clock and stops automatic updates. The installed Windows stays as it is.";

/// The name of the partition with the agent. Windows keeps a drive letter for it.
const PARTITION: [u8; 16] = *b"CranOS WinAgent1";
const DISK: [u8; 16] = *b"CranOS WinAgent0";
/// A partition with data, EBD0A0A2-B9E5-4433-87C0-68B6B72699C7.
const DATA_PARTITION: [u8; 16] =
    [0xA2, 0xA0, 0xD0, 0xEB, 0xE5, 0xB9, 0x33, 0x44, 0x87, 0xC0, 0x68, 0xB6, 0xB7, 0x26, 0x99, 0xC7];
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
    /// The time, the requests to the disks and the halts at the last look.
    last: (u64, u64, u64),
    /// The last look at which Windows had done something.
    worked_ns: u64,
    quiet_looks: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    Wait,
    /// `quiet`: Windows ended the work after its start. An early copy for a waiting person repeats the rest of
    /// this work in each container, so CranOS makes another one later.
    Store { quiet: bool },
    /// The agent does not come. The sign-in can wait for a password.
    GiveUp,
    /// Windows does nothing more, and its agent does not answer.
    StandsStill,
}

impl Preparation {
    const LOOK_NS: u64 = 1_000_000_000;
    const QUIET_LOOKS: u32 = 5;
    /// In one second.
    const FEW_REQUESTS: u64 = 50;
    /// Windows wakes for each tick of its clock, so a processor without work halts often.
    const MANY_HALTS: u64 = 20;
    /// Some computers always work. Then CranOS stores Windows this long after the sign-in.
    pub const LONGEST_WORK_NS: u64 = 900_000_000_000;
    pub const LONGEST_START_NS: u64 = 1_200_000_000_000;
    /// A Windows without work halts at each tick of its clock, and a Windows with work reads its disk. One that
    /// does neither for this time does not go on.
    pub const LONGEST_STILL_NS: u64 = 60_000_000_000;
    /// The clock service asks for the time once in a second. Windows can restart itself before the sign-in, so
    /// an older question says nothing about the service.
    const CLOCK_NS: u64 = 5_000_000_000;
    /// Windows can refuse the clock service. Programs still open then.
    pub const LONGEST_CLOCK_NS: u64 = 120_000_000_000;

    /// `false` also when CranOS stores Windows only because it waited too long for the service.
    pub fn clock_works(&self, now_ns: u64, asked_ns: u64) -> bool {
        asked_ns > self.begin_ns && now_ns.saturating_sub(asked_ns) < Self::CLOCK_NS
    }

    pub fn new(now_ns: u64) -> Self {
        Self { begin_ns: now_ns, ready_ns: None, last: (now_ns, 0, 0), worked_ns: now_ns, quiet_looks: 0 }
    }

    /// Windows stood still for this time, so it could not work.
    pub fn stood_still(&mut self, passed_ns: u64) {
        self.begin_ns += passed_ns;
        self.last.0 += passed_ns;
        self.worked_ns += passed_ns;
        self.ready_ns = self.ready_ns.map(|since| since + passed_ns);
    }

    /// `ready`: a program could open now. `asked_ns`: the last time at which the clock service asked for the
    /// time, 0 before the first question. `wanted`: a program waits for the copy.
    pub fn look(&mut self, now_ns: u64, ready: bool, asked_ns: u64, wanted: bool, requests: u64, halts: u64) -> Next {
        let clock = self.clock_works(now_ns, asked_ns) || self.ready_ns.is_some_and(|since| now_ns - since > Self::LONGEST_CLOCK_NS);
        if ready && clock && wanted {
            return Next::Store { quiet: false };
        }
        let (then_ns, old_requests, old_halts) = self.last;
        if now_ns.saturating_sub(then_ns) < Self::LOOK_NS {
            return Next::Wait;
        }
        self.last = (now_ns, requests, halts);
        if ready || (requests, halts) != (old_requests, old_halts) {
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
        let quiet = in_a_second(requests.saturating_sub(old_requests)) < Self::FEW_REQUESTS
            && in_a_second(halts.saturating_sub(old_halts)) > Self::MANY_HALTS;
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

/// A disk with one FAT16 partition and the agent in it.
pub fn agent_disk(agent: &[u8]) -> Vec<u8> {
    let file_sectors = agent.len().div_ceil(SECTOR);
    // A file system with fewer blocks is no FAT16.
    let blocks = (file_sectors + 1024).max(4200);
    let fat = ((blocks + 2) * 2).div_ceil(SECTOR);
    let data = 1 + 2 * fat + 32;
    let size = data + blocks;
    let last = START + size - 1;
    let sectors = (last + 1 + ENTRIES * 128 / SECTOR + 1).next_multiple_of(8);
    let mut disk = vec![0; sectors * SECTOR];

    // The table of the partitions, once at each end of the disk.
    disk[446 + 4] = 0xEE;
    put(&mut disk, 446 + 8, &1u32.to_le_bytes());
    put(&mut disk, 446 + 12, &(sectors as u32 - 1).to_le_bytes());
    put(&mut disk, 510, &[0x55, 0xAA]);
    let mut entries = vec![0; ENTRIES * 128];
    put(&mut entries, 0, &DATA_PARTITION);
    put(&mut entries, 16, &PARTITION);
    put(&mut entries, 32, &(START as u64).to_le_bytes());
    put(&mut entries, 40, &(last as u64).to_le_bytes());
    // Read only: the service of the system starts from here, so no program of the person may change it.
    put(&mut entries, 48, &(1u64 << 60).to_le_bytes());
    let back = sectors - 1;
    for (here, other, table) in [(1, back, 2), (back, 1, back - ENTRIES * 128 / SECTOR)] {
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
        put(&mut head, 88, &crc32_ieee(&entries).to_le_bytes());
        let sum = crc32_ieee(&head);
        put(&mut head, 16, &sum.to_le_bytes());
        put(&mut disk, here * SECTOR, &head);
        put(&mut disk, table * SECTOR, &entries);
    }

    let volume = &mut disk[START * SECTOR..];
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
            let next = if block + 1 == file_sectors { 0xFFFF } else { block as u16 + 3 };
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
    disk
}

/// Gives the disk of the agent a drive letter that this Windows does not use. The letter comes back.
pub fn give_letter<F: File>(system: &mut Registry<F>) -> Result<char, &'static str> {
    let key = system.find_or_create("MountedDevices")?;
    let used = system.names(key)?;
    let name = |letter: char| format!(r"\DosDevices\{letter}:");
    let letter = ('D'..='Z')
        .rev()
        .find(|&letter| !used.iter().any(|one| one.eq_ignore_ascii_case(&name(letter))))
        .ok_or("this Windows uses all drive letters")?;
    let mut place = b"DMIO:ID:".to_vec();
    place.extend_from_slice(&PARTITION);
    system.set(key, &name(letter), &Value::Bytes(&place))?;
    Ok(letter)
}

/// Keeps the clock right. Windows reads the clock of the computer as UTC, so its own time zone can differ
/// from the zone of CranOS. The service corrects the time of a copy, see
/// `tools/cranos-win-agent/src/clock.rs`.
pub fn set_clock<F: File>(system: &mut Registry<F>, letter: char) -> Result<(), &'static str> {
    const NO_SETS: &str = "this Windows has no settings for its services";
    let select = system.find("Select")?.ok_or(NO_SETS)?;
    let (4, current) = system.get(select, "Current")?.ok_or(NO_SETS)? else { return Err(NO_SETS) };
    let current = u32::from_le_bytes(current.try_into().map_err(|_| NO_SETS)?);
    let current = format!("ControlSet{current:03}");
    system.find(&format!(r"{current}\Services"))?.ok_or(NO_SETS)?;
    let key = system.find_or_create(&format!(r"{current}\Control\TimeZoneInformation"))?;
    system.set(key, "RealTimeIsUniversal", &Value::Number(1))?;
    let key = system.find_or_create(&format!(r"{current}\Services\CranOS"))?;
    // A process of its own that starts with Windows. Windows goes on when it does not start.
    for (name, number) in [("Type", 0x10), ("Start", 2), ("ErrorControl", 0)] {
        system.set(key, name, &Value::Number(number))?;
    }
    system.set(key, "ImagePath", &Value::Command(&format!(r"{letter}:\CRANOS.EXE --service")))?;
    system.set(key, "ObjectName", &Value::Text("LocalSystem"))
}

/// Opens the agent after the sign-in instead of the desktop, and changes no installed program.
pub fn set_programs<F: File>(software: &mut Registry<F>, letter: char) -> Result<(), &'static str> {
    let key = software.find(r"Microsoft\Windows NT\CurrentVersion\Winlogon")?.ok_or("this Windows has no sign-in")?;
    software.set(key, "Shell", &Value::Text(&format!(r"{letter}:\CRANOS.EXE")))?;
    // Windows cannot keep an update in a container. See "The stored Windows" in docs/windows.md.
    let key = software.find_or_create(r"Policies\Microsoft\Windows\WindowsUpdate\AU")?;
    software.set(key, "NoAutoUpdate", &Value::Number(1))
}

/// Where the settings lie on the partition of Windows.
pub const SOFTWARE: &str = "Windows/System32/config/SOFTWARE";
pub const SYSTEM: &str = "Windows/System32/config/SYSTEM";

/// The starts of the partitions on a disk, in bytes. `read` gives one sector.
pub fn partitions(mut read: impl FnMut(u64, &mut [u8; SECTOR]) -> bool) -> Result<Vec<u64>, String> {
    let mut sector = [0; SECTOR];
    let word = |sector: &[u8; SECTOR], at: usize| u32::from_le_bytes(core::array::from_fn(|i| sector[at + i]));
    if !read(1, &mut sector) || &sector[..8] != b"EFI PART" {
        return Err(String::from("the disk has no table of partitions"));
    }
    let table = u64::from(word(&sector, 72));
    let (count, size) = (word(&sector, 80).min(256) as usize, word(&sector, 84) as usize);
    if size != 128 {
        return Err(String::from("the table of partitions has an unknown form"));
    }
    let mut found = Vec::new();
    for at in 0..count.div_ceil(4) {
        if !read(table + at as u64, &mut sector) {
            return Err(String::from("the table of partitions is damaged"));
        }
        for entry in sector.chunks_exact(128).filter(|entry| entry[..16] != [0; 16]) {
            found.push(u64::from_le_bytes(core::array::from_fn(|i| entry[32 + i])) * SECTOR as u64);
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_starts_the_service_of_the_current_settings() {
        let mut file = crate::registry::tests::empty();
        let mut system = Registry::open(&mut file).unwrap();
        assert!(set_clock(&mut system, 'Z').is_err());
        let select = system.find_or_create("Select").unwrap();
        system.set(select, "Current", &Value::Number(12)).unwrap();
        assert!(set_clock(&mut system, 'Z').is_err());
        system.find_or_create(r"ControlSet012\Services").unwrap();
        set_clock(&mut system, 'Z').unwrap();
        let key = system.find(r"ControlSet012\Services\CranOS").unwrap().unwrap();
        let command: Vec<u8> = "Z:\\CRANOS.EXE --service\0".encode_utf16().flat_map(u16::to_le_bytes).collect();
        assert_eq!(system.get(key, "ImagePath"), Ok(Some((2, command))));
        assert_eq!(system.get(key, "Start"), Ok(Some((4, vec![2, 0, 0, 0]))));
        let key = system.find(r"ControlSet012\Control\TimeZoneInformation").unwrap().unwrap();
        assert_eq!(system.get(key, "RealTimeIsUniversal"), Ok(Some((4, vec![1, 0, 0, 0]))));
    }

    #[test]
    fn the_disk_holds_the_agent() {
        for len in [0, 1, 512, 700_001, 3 << 20] {
            let agent: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let disk = agent_disk(&agent);
            let read = |at: u64, to: &mut [u8; SECTOR]| {
                to.copy_from_slice(&disk[at as usize * SECTOR..][..SECTOR]);
                true
            };
            assert_eq!(partitions(read), Ok(vec![START as u64 * 512]));
            let back = &disk[disk.len() - SECTOR..];
            assert_eq!(&back[..8], b"EFI PART");
            let volume = &disk[START * SECTOR..];
            let half = |at: usize| usize::from(u16::from_le_bytes([volume[at], volume[at + 1]]));
            let (fat, folder) = (half(22), half(14) + 2 * half(22));
            let blocks = u32::from_le_bytes(volume[32..36].try_into().unwrap()) as usize - folder - 32;
            assert!((4085..65_525).contains(&blocks) && fat * 256 >= blocks + 2, "{blocks} blocks");
            let entry = &volume[folder * SECTOR + 32..][..32];
            assert_eq!(&entry[..11], FILE);
            let mut block = usize::from(u16::from_le_bytes([entry[26], entry[27]]));
            let mut found = Vec::new();
            while (2..0xFFF8).contains(&block) {
                found.extend_from_slice(&volume[(folder + 32 + block - 2) * SECTOR..][..SECTOR]);
                block = half(SECTOR + block * 2);
            }
            found.truncate(u32::from_le_bytes(entry[28..32].try_into().unwrap()) as usize);
            assert!(found == agent, "the file of {len} bytes is wrong");
        }
    }

    const SECOND: u64 = 1_000_000_000;

    /// The answers of each half second. `work`: is the agent there, the requests and the halts in a second.
    fn answers(work: &[(u64, bool, u64, u64)]) -> (Next, u64) {
        let mut preparation = Preparation::new(0);
        let (mut now, mut requests, mut halts) = (0, 0, 0);
        for &(seconds, ready, new_requests, new_halts) in work {
            for _ in 0..2 * seconds {
                (now, requests, halts) = (now + SECOND / 2, requests + new_requests / 2, halts + new_halts / 2);
                let next = preparation.look(now, ready, now, false, requests, halts);
                if next != Next::Wait {
                    return (next, now / SECOND);
                }
            }
        }
        (Next::Wait, now / SECOND)
    }

    #[test]
    fn a_started_windows_is_stored_when_its_work_ends() {
        // It halts and reads nothing before the sign-in, but no program can open there.
        assert_eq!(answers(&[(60, false, 0, 64), (30, true, 900, 0), (20, true, 10, 64)]), (Next::Store { quiet: true }, 95));
        // Work on the processor without the disk, and work on the disk between halts.
        assert_eq!(answers(&[(50, true, 0, 0), (50, true, 500, 64)]).0, Next::Wait);
        // The agent goes away for a moment, so the count of the quiet looks starts again.
        let gap = [(4, true, 0, 64), (1, false, 0, 64), (4, true, 0, 64)];
        assert_eq!(answers(&gap).0, Next::Wait);
    }

    #[test]
    fn a_waiting_program_gets_its_windows_after_the_sign_in() {
        let mut preparation = Preparation::new(0);
        assert_eq!(preparation.look(60 * SECOND, false, 60 * SECOND, true, 0, 0), Next::Wait);
        assert_eq!(preparation.look(60 * SECOND + 1, true, 60 * SECOND, true, 9000, 0), Next::Store { quiet: false });
    }

    #[test]
    fn a_copy_has_the_clock_service_when_windows_starts_it() {
        for wanted in [true, false] {
            let mut preparation = Preparation::new(0);
            // The service worked before Windows restarted itself, and it starts again after the sign-in.
            for second in 1..=40 {
                let next = preparation.look(second * SECOND, second > 20, second.min(12) * SECOND, wanted, 0, 64 * second);
                assert_eq!(next, Next::Wait, "{second}");
            }
            assert_eq!(preparation.look(41 * SECOND, true, 41 * SECOND, wanted, 0, 64 * 41), Next::Store { quiet: !wanted });
            // Windows refuses the service.
            let mut preparation = Preparation::new(0);
            let limit = Preparation::LONGEST_CLOCK_NS / SECOND;
            let stored = (1..).find(|&second| {
                preparation.look(second * SECOND, true, 0, wanted, 0, 64 * second) == Next::Store { quiet: !wanted }
            });
            assert_eq!(stored, Some(limit + 2));
        }
    }

    #[test]
    fn a_windows_that_stands_still_does_not_hold_the_waiting_program() {
        // It stops before the sign-in, or after it, when the agent does not answer any more.
        assert_eq!(answers(&[(30, false, 900, 0), (100, false, 0, 0)]), (Next::StandsStill, 91));
        assert_eq!(answers(&[(30, true, 900, 0), (100, false, 0, 0)]), (Next::StandsStill, 91));
        // Work on the processor alone is no fault while the agent answers.
        assert_eq!(answers(&[(300, true, 0, 0)]).0, Next::Wait);
        assert_eq!(answers(&[(300, false, 0, 64)]).0, Next::Wait);
        assert_eq!(answers(&[(300, false, 2, 0)]).0, Next::Wait);
    }

    #[test]
    fn a_program_that_starts_goes_first_for_a_limited_time() {
        let mut give_way = GiveWay::default();
        assert!(!give_way.waits(SECOND, false));
        assert!(give_way.waits(2 * SECOND, true));
        assert!(give_way.waits(31 * SECOND, true));
        // This program never shows a window.
        assert!(!give_way.waits(32 * SECOND, true));
        assert!(!give_way.waits(90 * SECOND, true));
        // The next program goes first again.
        assert!(!give_way.waits(91 * SECOND, false));
        assert!(give_way.waits(92 * SECOND, true));
    }

    #[test]
    fn the_time_without_work_counts_for_no_limit() {
        // Windows stands still between two looks for longer than each limit.
        let pause = 2 * Preparation::LONGEST_START_NS;
        for ready in [false, true] {
            let mut preparation = Preparation::new(0);
            assert_eq!(preparation.look(10 * SECOND, ready, 0, false, 900, 0), Next::Wait);
            preparation.stood_still(pause);
            assert_eq!(preparation.look(pause + 11 * SECOND, ready, 0, false, 900, 0), Next::Wait);
        }
        // The clock service asks again after the pause, so its old question does not count.
        let mut preparation = Preparation::new(0);
        assert_eq!(preparation.look(60 * SECOND, true, 60 * SECOND, false, 0, 64), Next::Wait);
        preparation.stood_still(10 * SECOND);
        assert!(!preparation.clock_works(70 * SECOND, 60 * SECOND));
        assert!(preparation.clock_works(71 * SECOND, 71 * SECOND));
    }

    #[test]
    fn a_windows_that_never_rests_or_never_signs_in_has_a_limit() {
        let (next, at) = answers(&[(10, false, 0, 0), (1000, true, 900, 0)]);
        // A later copy would not be better.
        assert_eq!(next, Next::Store { quiet: true });
        assert!((910..=915).contains(&at), "{at}");
        let (next, at) = answers(&[(5000, false, 0, 64)]);
        assert_eq!(next, Next::GiveUp);
        assert!((1200..=1202).contains(&at), "{at}");
    }
}
