//! Small changes in a registry file of Windows (`regf`) while Windows does not run.
//!
//! CranOS keeps an installed Windows unchanged. The settings of a container go into the changed blocks
//! above its disk, before Windows starts (#415 point 102). This module finds a key, creates missing keys
//! and sets one value. It uses the free cells of the file, so the file keeps its size and its place.
//!
//! An offset inside the file counts from the end of the first 4 KiB, as in the file itself.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// The bytes of a registry file.
pub trait File {
    fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str>;
    fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str>;
}

pub enum Value<'a> {
    Text(&'a str),
    /// The program of a service.
    Command(&'a str),
    Number(u32),
    Bytes(&'a [u8]),
}

impl Value<'_> {
    fn kind(&self) -> u32 {
        match self {
            Self::Text(_) => 1,
            Self::Command(_) => 2,
            Self::Bytes(_) => 3,
            Self::Number(_) => 4,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        match self {
            Self::Text(text) | Self::Command(text) => text.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect(),
            Self::Number(number) => number.to_le_bytes().to_vec(),
            Self::Bytes(bytes) => bytes.to_vec(),
        }
    }
}

const BASE: u64 = 4096;
const NONE: u32 = u32::MAX;
const DAMAGED: &str = "a settings file of Windows is damaged";
/// The name has one byte for each character.
const PLAIN_KEY: u16 = 0x20;
const PLAIN_VALUE: u16 = 1;
/// The most entries of a list with 8 bytes for each one, and a size that finds a free place more easily.
const LONGEST_LIST: usize = 500;
const SHORT_LIST: usize = 120;
/// A value of up to 4 bytes lies inside its own record.
const INSIDE: u32 = 1 << 31;

pub struct Registry<F> {
    file: F,
    root: u32,
    /// The bytes of all bins.
    size: u32,
    /// No free cell lies before this bin.
    bin: u32,
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    bytes.get(at..at + 2).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]))
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    bytes.get(at..at + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn name_of(bytes: &[u8], plain: bool) -> String {
    if plain {
        return bytes.iter().map(|&b| char::from(b)).collect();
    }
    char::decode_utf16(bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])))
        .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect()
}

fn same(one: &str, two: &str) -> bool {
    one.chars().flat_map(char::to_uppercase).eq(two.chars().flat_map(char::to_uppercase))
}

fn name_hash(name: &str) -> u32 {
    name.to_uppercase().encode_utf16().fold(0, |hash: u32, c| hash.wrapping_mul(37).wrapping_add(u32::from(c)))
}

fn list_head(kind: &[u8; 2], count: usize) -> Vec<u8> {
    let mut list = kind.to_vec();
    list.extend_from_slice(&(count as u16).to_le_bytes());
    list
}

fn key_record(name: &str, parent: u32, security: u32, time: &[u8]) -> Vec<u8> {
    let mut key = vec![0; 76];
    key[..2].copy_from_slice(b"nk");
    key[2..4].copy_from_slice(&PLAIN_KEY.to_le_bytes());
    key[4..12].copy_from_slice(time);
    key[16..20].copy_from_slice(&parent.to_le_bytes());
    for list in [28, 32, 40, 48] {
        key[list..list + 4].copy_from_slice(&NONE.to_le_bytes());
    }
    key[44..48].copy_from_slice(&security.to_le_bytes());
    key[72..74].copy_from_slice(&(name.len() as u16).to_le_bytes());
    key.extend_from_slice(name.as_bytes());
    key
}

impl<F: File> Registry<F> {
    /// Opens a file that Windows closed completely. Otherwise its newest settings lie in another file.
    pub fn open(mut file: F) -> Result<Self, &'static str> {
        let mut head = [0; 512];
        file.read(0, &mut head)?;
        let sum = head[..508].chunks_exact(4).fold(0, |sum, word| sum ^ u32_at(word, 0));
        let sum = match sum {
            0 => 1,
            NONE => NONE - 1,
            sum => sum,
        };
        if &head[..4] != b"regf" || sum != u32_at(&head, 508) || u32_at(&head, 20) != 1 {
            return Err(DAMAGED);
        }
        if u32_at(&head, 4) != u32_at(&head, 8) {
            return Err("Windows did not write all its settings");
        }
        Ok(Self { file, root: u32_at(&head, 36), size: u32_at(&head, 40), bin: 0 })
    }

    fn read(&mut self, at: u32, len: usize) -> Result<Vec<u8>, &'static str> {
        if u64::from(at) + len as u64 > u64::from(self.size) {
            return Err(DAMAGED);
        }
        let mut bytes = vec![0; len];
        self.file.read(BASE + u64::from(at), &mut bytes)?;
        Ok(bytes)
    }

    fn write(&mut self, at: u32, bytes: &[u8]) -> Result<(), &'static str> {
        self.file.write(BASE + u64::from(at), bytes)
    }

    /// The content of a used cell.
    fn cell(&mut self, at: u32) -> Result<Vec<u8>, &'static str> {
        let size = u32_at(&self.read(at, 4)?, 0) as i32;
        if size >= -4 || size < -(1 << 20) {
            return Err(DAMAGED);
        }
        self.read(at + 4, (-size) as usize - 4)
    }

    /// Puts the bytes into a free cell of the file.
    fn add(&mut self, bytes: &[u8]) -> Result<u32, &'static str> {
        let need = (bytes.len() as u32 + 4).next_multiple_of(8);
        let mut full = true;
        let mut bin = self.bin;
        while bin < self.size {
            let head = self.read(bin, 12)?;
            let size = u32_at(&head, 8);
            if &head[..4] != b"hbin" || size < 4096 || size % 4096 != 0 {
                return Err(DAMAGED);
            }
            let cells = self.read(bin, size as usize)?;
            let mut at = 32;
            while at + 8 <= cells.len() {
                let found = u32_at(&cells, at) as i32;
                let len = found.unsigned_abs();
                if len < 8 || len % 8 != 0 || at + len as usize > cells.len() {
                    return Err(DAMAGED);
                }
                full &= found < 0;
                if found > 0 && len >= need {
                    let place = bin + at as u32;
                    // The rest stays free. Its size goes into the file before the cell gets its user.
                    if len > need {
                        self.write(place + need, &(len - need).to_le_bytes())?;
                    }
                    let mut cell = (need as i32).wrapping_neg().to_le_bytes().to_vec();
                    cell.extend_from_slice(bytes);
                    cell.resize(need as usize, 0);
                    self.write(place, &cell)?;
                    return Ok(place);
                }
                at += len as usize;
            }
            bin += size;
            if full {
                self.bin = bin;
            }
        }
        Err("a settings file of Windows has no free place")
    }

    /// All keys inside a key, in the order of the file.
    fn children(&mut self, key: &[u8]) -> Result<Vec<u32>, &'static str> {
        if u32_at(key, 20) == 0 {
            return Ok(Vec::new());
        }
        let list = self.cell(u32_at(key, 28))?;
        self.entries(&list, true)
    }

    fn entries(&mut self, list: &[u8], outer: bool) -> Result<Vec<u32>, &'static str> {
        let step = match list.get(..2) {
            Some(b"lf" | b"lh") => 8,
            Some(b"li" | b"ri") => 4,
            _ => return Err(DAMAGED),
        };
        let count = usize::from(u16_at(list, 2));
        if list.len() < 4 + count * step {
            return Err(DAMAGED);
        }
        let entries: Vec<u32> = (0..count).map(|i| u32_at(list, 4 + i * step)).collect();
        if &list[..2] != b"ri" {
            return Ok(entries);
        }
        if !outer {
            return Err(DAMAGED);
        }
        let mut all = Vec::new();
        for part in entries {
            let part = self.cell(part)?;
            all.extend(self.entries(&part, false)?);
        }
        Ok(all)
    }

    fn key(&mut self, at: u32) -> Result<Vec<u8>, &'static str> {
        let key = self.cell(at)?;
        if key.len() < 76 || &key[..2] != b"nk" || key.len() < 76 + usize::from(u16_at(&key, 72)) {
            return Err(DAMAGED);
        }
        Ok(key)
    }

    fn key_name(key: &[u8]) -> String {
        name_of(&key[76..76 + usize::from(u16_at(key, 72))], u16_at(key, 2) & PLAIN_KEY != 0)
    }

    fn child(&mut self, parent: u32, name: &str) -> Result<Option<u32>, &'static str> {
        let parent = self.key(parent)?;
        for at in self.children(&parent)? {
            let key = self.key(at)?;
            if same(&Self::key_name(&key), name) {
                return Ok(Some(at));
            }
        }
        Ok(None)
    }

    /// Finds a key. The parts of the path have `\` between them.
    pub fn find(&mut self, path: &str) -> Result<Option<u32>, &'static str> {
        let mut at = self.root;
        for name in path.split('\\').filter(|name| !name.is_empty()) {
            match self.child(at, name)? {
                Some(next) => at = next,
                None => return Ok(None),
            }
        }
        Ok(Some(at))
    }

    /// Finds a key and creates the missing parts of its path.
    pub fn find_or_create(&mut self, path: &str) -> Result<u32, &'static str> {
        let mut at = self.root;
        for name in path.split('\\').filter(|name| !name.is_empty()) {
            at = match self.child(at, name)? {
                Some(next) => next,
                None => self.create(at, name)?,
            };
        }
        Ok(at)
    }

    fn create(&mut self, parent: u32, name: &str) -> Result<u32, &'static str> {
        let above = self.key(parent)?;
        let mut children = Vec::new();
        for at in self.children(&above)? {
            let key = self.key(at)?;
            children.push((Self::key_name(&key).to_uppercase(), at));
        }
        // The new key has the rights of the key above it.
        let security = u32_at(&above, 44);
        let rights = self.cell(security)?;
        if rights.len() < 20 || &rights[..2] != b"sk" {
            return Err(DAMAGED);
        }
        let new = self.add(&key_record(name, parent, security, &above[4..12]))?;
        children.push((name.to_uppercase(), new));
        children.sort_by(|one, two| one.0.encode_utf16().cmp(two.0.encode_utf16()));
        // Windows gives one list at most 4 KiB. A key with more parts has a list of short lists.
        let long = children.len() > LONGEST_LIST;
        let mut lists = Vec::new();
        for part in children.chunks(if long { SHORT_LIST } else { LONGEST_LIST }) {
            let mut list = list_head(b"lh", part.len());
            for (name, at) in part {
                list.extend_from_slice(&at.to_le_bytes());
                list.extend_from_slice(&name_hash(name).to_le_bytes());
            }
            lists.push(self.add(&list)?);
        }
        let list = if long {
            let mut index = list_head(b"ri", lists.len());
            index.extend(lists.iter().flat_map(|at| at.to_le_bytes()));
            self.add(&index)?
        } else {
            lists[0]
        };
        self.write(security + 4 + 12, &(u32_at(&rights, 12) + 1).to_le_bytes())?;
        let longest = u32_at(&above, 52).max(name.len() as u32 * 2);
        for (field, value) in [(20, children.len() as u32), (28, list), (52, longest)] {
            self.write(parent + 4 + field, &value.to_le_bytes())?;
        }
        Ok(new)
    }

    fn values(&mut self, key: &[u8]) -> Result<Vec<(u32, String, Vec<u8>)>, &'static str> {
        let count = u32_at(key, 36) as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        let list = self.cell(u32_at(key, 40))?;
        if list.len() < count * 4 {
            return Err(DAMAGED);
        }
        let mut found = Vec::new();
        for i in 0..count {
            let at = u32_at(&list, i * 4);
            let value = self.cell(at)?;
            let end = 20 + usize::from(u16_at(&value, 2));
            if value.len() < end || &value[..2] != b"vk" {
                return Err(DAMAGED);
            }
            let name = name_of(&value[20..end], u16_at(&value, 16) & PLAIN_VALUE != 0);
            found.push((at, name, value));
        }
        Ok(found)
    }

    /// The type and the bytes of a value of up to 16 KiB.
    pub fn get(&mut self, key: u32, name: &str) -> Result<Option<(u32, Vec<u8>)>, &'static str> {
        let key = self.key(key)?;
        let Some((_, _, value)) = self.values(&key)?.into_iter().find(|(_, one, _)| same(one, name)) else {
            return Ok(None);
        };
        let len = (u32_at(&value, 4) & !INSIDE) as usize;
        let mut bytes = if u32_at(&value, 4) & INSIDE != 0 {
            value[8..12].to_vec()
        } else if len == 0 {
            Vec::new()
        } else {
            self.cell(u32_at(&value, 8))?
        };
        if bytes.len() < len {
            return Err(DAMAGED);
        }
        bytes.truncate(len);
        Ok(Some((u32_at(&value, 12), bytes)))
    }

    pub fn names(&mut self, key: u32) -> Result<Vec<String>, &'static str> {
        let key = self.key(key)?;
        Ok(self.values(&key)?.into_iter().map(|(_, name, _)| name).collect())
    }

    /// Sets a value. The old bytes of a changed value stay in the file without a user.
    pub fn set(&mut self, key: u32, name: &str, value: &Value<'_>) -> Result<(), &'static str> {
        let bytes = value.bytes();
        let mut record = vec![0; 20];
        record[..2].copy_from_slice(b"vk");
        record[2..4].copy_from_slice(&(name.len() as u16).to_le_bytes());
        let mut len = bytes.len() as u32;
        if bytes.len() <= 4 {
            len |= INSIDE;
            record[8..8 + bytes.len()].copy_from_slice(&bytes);
        } else {
            let data = self.add(&bytes)?;
            record[8..12].copy_from_slice(&data.to_le_bytes());
        }
        record[4..8].copy_from_slice(&len.to_le_bytes());
        record[12..16].copy_from_slice(&value.kind().to_le_bytes());
        record[16..18].copy_from_slice(&PLAIN_VALUE.to_le_bytes());

        let above = self.key(key)?;
        let values = self.values(&above)?;
        if let Some((at, _, _)) = values.iter().find(|(_, one, _)| same(one, name)) {
            return self.write(at + 4 + 4, &record[4..16]);
        }
        record.extend_from_slice(name.as_bytes());
        let new = self.add(&record)?;
        let list: Vec<u8> = values.iter().map(|(at, _, _)| *at).chain([new]).flat_map(u32::to_le_bytes).collect();
        let list = self.add(&list)?;
        let names = u32_at(&above, 60).max(name.len() as u32 * 2);
        let longest = u32_at(&above, 64).max(bytes.len() as u32);
        for (field, value) in [(36, values.len() as u32 + 1), (40, list), (60, names), (64, longest)] {
            self.write(key + 4 + field, &value.to_le_bytes())?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use alloc::format;

    use super::*;

    impl File for &mut Vec<u8> {
        fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
            let at = at as usize;
            to.copy_from_slice(self.get(at..at + to.len()).ok_or("outside")?);
            Ok(())
        }

        fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str> {
            let at = at as usize;
            self.get_mut(at..at + from.len()).ok_or("outside")?.copy_from_slice(from);
            Ok(())
        }
    }

    /// A file with an empty root key, its rights and two bins.
    pub(crate) fn empty() -> Vec<u8> {
        empty_with(2)
    }

    fn empty_with(bins: u32) -> Vec<u8> {
        let size = bins * 4096;
        let mut file = vec![0; 4096 + size as usize];
        file[..4].copy_from_slice(b"regf");
        for (at, value) in [(4, 7u32), (8, 7), (20, 1), (24, 5), (32, 1), (36, 32), (40, size), (44, 1)] {
            file[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        for bin in (0..size).step_by(4096) {
            let at = 4096 + bin as usize;
            file[at..at + 4].copy_from_slice(b"hbin");
            file[at + 4..at + 8].copy_from_slice(&bin.to_le_bytes());
            file[at + 8..at + 12].copy_from_slice(&4096u32.to_le_bytes());
            file[at + 32..at + 36].copy_from_slice(&(4096u32 - 32).to_le_bytes());
        }
        let sum = file[..508].chunks_exact(4).fold(0, |sum, word| sum ^ u32_at(word, 0));
        file[508..512].copy_from_slice(&sum.to_le_bytes());
        let mut registry = Registry::open(&mut file).unwrap();
        let root = registry.add(&key_record("ROOT", 0, 0, &[9; 8])).unwrap();
        assert_eq!(root, 32);
        let mut rights = vec![0; 40];
        rights[..2].copy_from_slice(b"sk");
        rights[12] = 1;
        let rights = registry.add(&rights).unwrap();
        registry.write(root + 4 + 44, &rights.to_le_bytes()).unwrap();
        file
    }

    /// Every byte of the bins belongs to exactly one cell.
    fn check(file: &[u8]) {
        for bin in file[4096..].chunks_exact(4096) {
            let mut at = 32;
            while at < bin.len() {
                let size = (u32_at(bin, at) as i32).unsigned_abs() as usize;
                assert!(size >= 8 && size % 8 == 0, "a cell of {size} bytes at {at}");
                at += size;
            }
            assert_eq!(at, bin.len());
        }
    }

    #[test]
    fn a_container_gets_its_settings() {
        let mut file = empty();
        let mut registry = Registry::open(&mut file).unwrap();
        let key = registry.find_or_create(r"Microsoft\Windows NT\CurrentVersion\Winlogon").unwrap();
        registry.set(key, "Shell", &Value::Text("explorer.exe")).unwrap();
        registry.set(key, "Userinit", &Value::Text(r"C:\Windows\system32\userinit.exe,")).unwrap();
        registry.set(key, "shell", &Value::Text(r"Q:\cranos-win-agent.exe")).unwrap();
        let update = registry.find_or_create(r"Policies\Microsoft\Windows\WindowsUpdate\AU").unwrap();
        registry.set(update, "NoAutoUpdate", &Value::Number(1)).unwrap();
        registry.set(update, r"\DosDevices\Q:", &Value::Bytes(b"DMIO:ID:0123456789abcdef")).unwrap();

        let mut registry = Registry::open(&mut file).unwrap();
        assert_eq!(registry.find(r"microsoft\WINDOWS nt\currentversion\winlogon"), Ok(Some(key)));
        assert_eq!(registry.find(r"Microsoft\Windows"), Ok(None));
        assert_eq!(registry.names(key).unwrap(), ["Shell", "Userinit"]);
        let (kind, shell) = registry.get(key, "Shell").unwrap().unwrap();
        assert_eq!((kind, name_of(&shell, false).as_str()), (1, "Q:\\cranos-win-agent.exe\0"));
        assert_eq!(registry.get(update, "noautoupdate"), Ok(Some((4, vec![1, 0, 0, 0]))));
        assert_eq!(registry.get(update, r"\dosdevices\q:").unwrap().unwrap().1, b"DMIO:ID:0123456789abcdef");
        assert_eq!(registry.get(update, "other"), Ok(None));
        // The root and the 9 new keys share one record of rights.
        let root = registry.key(32).unwrap();
        let rights = registry.cell(u32_at(&root, 44)).unwrap();
        assert_eq!(u32_at(&rights, 12), 10);
        check(&file);
    }

    #[test]
    fn keys_stay_in_order_in_all_kinds_of_lists() {
        let mut file = empty();
        let mut registry = Registry::open(&mut file).unwrap();
        for name in ["Zebra", "apple", "Mango", "banana"] {
            registry.find_or_create(name).unwrap();
        }
        // Large files split the list of a key into parts.
        let root = registry.key(32).unwrap();
        let all = registry.children(&root).unwrap();
        let part = |entries: &[u32]| {
            let mut list = list_head(b"li", entries.len());
            list.extend(entries.iter().flat_map(|at| at.to_le_bytes()));
            list
        };
        let parts = [registry.add(&part(&all[..1])).unwrap(), registry.add(&part(&all[1..])).unwrap()];
        let mut index = part(&parts);
        index[..2].copy_from_slice(b"ri");
        let index = registry.add(&index).unwrap();
        registry.write(32 + 4 + 28, &index.to_le_bytes()).unwrap();
        registry.find_or_create("cherry").unwrap();
        let root = registry.key(32).unwrap();
        let mut names = Vec::new();
        for at in registry.children(&root).unwrap() {
            let key = registry.key(at).unwrap();
            names.push(Registry::<&mut Vec<u8>>::key_name(&key));
        }
        assert_eq!(names, ["apple", "banana", "cherry", "Mango", "Zebra"]);
        check(&file);
    }

    #[test]
    fn a_key_can_have_a_thousand_parts() {
        let mut file = empty_with(120);
        let mut registry = Registry::open(&mut file).unwrap();
        let services = registry.find_or_create("Services").unwrap();
        let mut keys: Vec<(String, u32)> = Vec::new();
        for i in 0..1000 {
            let name = format!("Service{:03}", i * 7 % 1000);
            // Only the last keys go the slow way through the whole list.
            let at = registry.add(&key_record(&name, services, 0, &[0; 8])).unwrap();
            keys.push((name, at));
        }
        keys.sort();
        let mut lists = Vec::new();
        for part in keys.chunks(500) {
            let mut list = list_head(b"li", part.len());
            list.extend(part.iter().flat_map(|(_, at)| at.to_le_bytes()));
            lists.push(registry.add(&list).unwrap());
        }
        let mut index = list_head(b"ri", 2);
        index.extend(lists.iter().flat_map(|at| at.to_le_bytes()));
        let index = registry.add(&index).unwrap();
        registry.write(services + 4 + 20, &1000u32.to_le_bytes()).unwrap();
        registry.write(services + 4 + 28, &index.to_le_bytes()).unwrap();

        let new = registry.find_or_create(r"Services\Service5005").unwrap();
        assert_eq!(registry.find(r"Services\service5005"), Ok(Some(new)));
        assert_eq!(registry.find(r"Services\Service999"), Ok(Some(keys[999].1)));
        let key = registry.key(services).unwrap();
        assert_eq!(u32_at(&key, 20), 1001);
        let mut names = Vec::new();
        for at in registry.children(&key).unwrap() {
            let key = registry.key(at).unwrap();
            names.push(Registry::<&mut Vec<u8>>::key_name(&key));
        }
        assert!(names.len() == 1001 && names.is_sorted());
        check(&file);
    }

    #[test]
    fn a_file_that_windows_did_not_close_stays_unchanged() {
        let mut file = empty();
        file[4] = 8;
        assert!(Registry::open(&mut file).is_err());
        let sum = file[..508].chunks_exact(4).fold(0, |sum, word| sum ^ u32_at(word, 0));
        file[508..512].copy_from_slice(&sum.to_le_bytes());
        assert_eq!(Registry::open(&mut file).err(), Some("Windows did not write all its settings"));
        let mut file = empty();
        let mut registry = Registry::open(&mut file).unwrap();
        let long = "x".repeat(5000);
        assert!(registry.set(32, "Shell", &Value::Text(&long)).is_err());
        assert_eq!(registry.names(32), Ok(Vec::new()));
        check(&file);
    }
}
