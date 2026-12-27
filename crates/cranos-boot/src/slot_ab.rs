//! Only the ESP that supplied the running EFI image can nominate a kernel.
//! Try a confirmed trial, the newest valid stable copy, then embedded recovery.
use crate::{elf, uefi::*};
use cranos_boot_info::{digest::sha256, slots::*};

// EFI_LOADED_IMAGE_PROTOCOL through DeviceHandle.
#[repr(C)]
struct LoadedImage {
    revision: u32,
    parent: Handle,
    table: *mut SystemTable,
    device: Handle,
}

const LOADED_IMAGE: Guid = Guid {
    data1: 0x5b1b31a1,
    data2: 0x9562,
    data3: 0x11d2,
    data4: [0x8e, 0x3f, 0, 0xa0, 0xc9, 0x69, 0x72, 0x3b],
};

struct File(*mut FileProtocol);

impl Drop for File {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                ((*self.0).close)(self.0);
            }
        }
    }
}

impl TrialFile for File {
    fn seek(&mut self, offset: usize) -> Option<()> {
        let status = unsafe { ((*self.0).set_position)(self.0, offset as u64) };
        (status == EFI_SUCCESS).then_some(())
    }

    fn write(&mut self, count: &[u8]) -> Option<usize> {
        let mut n = count.len();
        let status = unsafe { ((*self.0).write)(self.0, &mut n, count.as_ptr().cast()) };
        (status == EFI_SUCCESS).then_some(n)
    }

    fn flush(&mut self) -> Option<()> {
        let status = unsafe { ((*self.0).flush)(self.0) };
        (status == EFI_SUCCESS).then_some(())
    }

    fn close(mut self) -> Option<()> {
        let f = core::mem::replace(&mut self.0, core::ptr::null_mut());
        let status = unsafe { ((*f).close)(f) };
        (status == EFI_SUCCESS).then_some(())
    }
}

pub fn boot_device(bs: &BootServices, image: Handle) -> Option<Handle> {
    let mut loaded = core::ptr::null_mut();
    if (bs.handle_protocol)(image, &LOADED_IMAGE, &mut loaded) != EFI_SUCCESS || loaded.is_null() {
        return None;
    }
    let device = unsafe { (*loaded.cast::<LoadedImage>()).device };
    (!device.is_null()).then_some(device)
}

/// Queries `EFI_PARTITION_INFO_PROTOCOL` for GPT `UniquePartitionGUID`, falling back to
/// `EFI_DEVICE_PATH_PROTOCOL` Hard Drive Media Device Path on UEFI 2.0-2.6 firmware that omits
/// `EFI_PARTITION_INFO_PROTOCOL`. A zero or unavailable GUID disables update writes.
pub fn esp_guid(bs: &BootServices, device: Handle) -> Option<[u8; 16]> {
    const PARTITION_INFO: Guid = Guid {
        data1: 0x8cf2f62c,
        data2: 0xbc9b,
        data3: 0x4821,
        data4: [0x80, 0x8d, 0xec, 0x9e, 0xc4, 0x21, 0xa1, 0xa0],
    };
    let mut info = core::ptr::null_mut();
    if (bs.handle_protocol)(device, &PARTITION_INFO, &mut info) == EFI_SUCCESS && !info.is_null() {
        let prefix = unsafe { &*info.cast::<[u8; 48]>() };
        return (prefix[4..8] == 2u32.to_le_bytes() && prefix[8] == 1)
            .then(|| prefix[32..48].try_into().unwrap());
    }

    let mut dp = core::ptr::null_mut();
    if (bs.handle_protocol)(device, &DEVICE_PATH_PROTOCOL_GUID, &mut dp) != EFI_SUCCESS
        || dp.is_null()
    {
        return None;
    }

    // Walk node-by-node so we never read past the End-of-Hardware-Device-Path terminator.
    const MAX_DEVICE_PATH_BYTES: usize = 4096;
    let base = dp.cast::<u8>();
    let mut offset = 0usize;
    while offset + 4 <= MAX_DEVICE_PATH_BYTES {
        let hdr = unsafe { core::slice::from_raw_parts(base.add(offset), 4) };
        let len = usize::from(u16::from_le_bytes([hdr[2], hdr[3]]));
        if len < 4 || len > MAX_DEVICE_PATH_BYTES - offset {
            return None;
        }
        if hdr[0] == 0x7f && hdr[1] == 0xff {
            return None;
        }
        if hdr[0] == 0x04 && hdr[1] == 0x01 && len >= 42 {
            let node = unsafe { core::slice::from_raw_parts(base.add(offset), len) };
            if let Some(guid) = parse_hard_drive_gpt_guid(node) {
                return Some(guid);
            }
        }
        offset += len;
    }
    None
}

const EFI_CRANOS_UTF16: [u16; 12] = crate::uefi::utf16_const(r"\EFI\cranos");

impl File {
    fn cranos_dir(bs: &BootServices, device: Handle) -> Option<Self> {
        let mut fs = core::ptr::null_mut();
        if device.is_null()
            || (bs.handle_protocol)(device, &SIMPLE_FILE_SYSTEM_PROTOCOL_GUID, &mut fs)
                != EFI_SUCCESS
            || fs.is_null()
        {
            return None;
        }
        let fs = fs.cast::<SimpleFileSystemProtocol>();
        let mut root = core::ptr::null_mut();
        let status = unsafe { ((*fs).open_volume)(fs, &mut root) };
        if status != EFI_SUCCESS || root.is_null() {
            return None;
        }
        Self(root).open_utf16(&EFI_CRANOS_UTF16, false)
    }

    fn open_utf16(&self, path: &[u16], write: bool) -> Option<Self> {
        let mut f = core::ptr::null_mut();
        let mode = if write {
            FILE_MODE_READ | FILE_MODE_WRITE
        } else {
            FILE_MODE_READ
        };
        let status = unsafe { ((*self.0).open)(self.0, &mut f, path.as_ptr(), mode, 0) };
        (status == EFI_SUCCESS && !f.is_null()).then(|| Self(f))
    }

    fn open(&self, name: &str, write: bool) -> Option<Self> {
        let mut path = [0u16; 64];
        let len = name.len().min(path.len() - 1);
        for (slot, &c) in path[..len].iter_mut().zip(&name.as_bytes()[..len]) {
            *slot = u16::from(c);
        }
        path[len] = 0;
        self.open_utf16(&path, write)
    }

    fn size(&self) -> Option<usize> {
        let mut header = [0u64; 32];
        let mut n = size_of_val(&header);
        let status = unsafe {
            ((*self.0).get_info)(self.0, &FILE_INFO_ID, &mut n, header.as_mut_ptr().cast())
        };
        if status != EFI_SUCCESS || n < size_of::<FileInfoHeader>() {
            return None;
        }
        usize::try_from(header[1]).ok()
    }

    fn read(&self, mut dst: &mut [u8]) -> Option<()> {
        while !dst.is_empty() {
            let limit = dst.len().min(16 * 1024 * 1024);
            let mut n = limit;
            let status = unsafe { ((*self.0).read)(self.0, &mut n, dst.as_mut_ptr().cast()) };
            if status != EFI_SUCCESS || n == 0 || n > limit {
                return None;
            }
            dst = &mut dst[n..];
        }
        Some(())
    }

    fn metadata<'a>(&self, name: &str, buf: &'a mut [u8]) -> Option<&'a mut [u8]> {
        let file = self.open(name, false)?;
        let exact = buf.get_mut(..file.size()?)?;
        file.read(exact)?;
        Some(exact)
    }

    fn consume(&self, meta: Candidate, raw: &mut [u8]) -> Option<()> {
        meta.consume(raw, self.open(TRIAL_META, true)?, |buf| {
            Some(self.metadata(TRIAL_META, buf)?.len())
        })
    }

    fn load(
        &self,
        bs: &BootServices,
        st: &SystemTable,
        name: &str,
        image: Image,
    ) -> Option<elf::LoadedKernel> {
        let file = self.open(name, false)?;
        if file.size()? != image.size {
            return None;
        }
        let pages = image.size.div_ceil(4096);
        let mut phys = 0;
        if (bs.allocate_pages)(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, pages, &mut phys) != EFI_SUCCESS
        {
            return None;
        }
        let kernel = (|| {
            if phys == 0 {
                return None;
            }
            let bytes = unsafe { core::slice::from_raw_parts_mut(phys as *mut u8, image.size) };
            file.read(bytes)?;
            if sha256(bytes) != image.hash {
                print_ascii(st, "[cranos-boot] Kernel SHA-256 mismatch\n");
                return None;
            }
            if name == TRIAL_IMAGE {
                print_ascii(st, "[cranos-boot] Booting verified Slot B\n");
            }
            match elf::load_kernel_elf(bs, bytes) {
                Ok(k) => Some(k),
                Err(reason) => {
                    print_ascii(
                        st,
                        if name == TRIAL_IMAGE {
                            "[cranos-boot] Slot B ELF failed: "
                        } else {
                            "[cranos-boot] Stable ELF failed: "
                        },
                    );
                    print_ascii(st, reason);
                    print_ascii(st, "\n");
                    None
                }
            }
        })();
        (bs.free_pages)(phys, pages);
        kernel
    }
}

pub fn select(
    bs: &BootServices,
    st: &SystemTable,
    device: Handle,
) -> Option<(elf::LoadedKernel, u8, BootUpdate)> {
    let root = File::cranos_dir(bs, device)?;
    let banks = BANKS.map(|(meta, _)| Stable::decode(root.metadata(meta, &mut [0; Stable::LEN])?));
    let order = newest_first(&banks);
    let current = banks[order[0]];
    let mut buf = [0u8; MAX_META];
    let candidate = root
        .metadata(TRIAL_META, &mut buf)
        .and_then(|raw| Some((Candidate::decode(raw)?, raw)));
    if let Some((meta, _)) = &candidate {
        if meta.image.size == 0 {
            return None;
        }
        // Existing promoted B installations stay usable until the first
        // migration. A legacy flag cannot override a committed generation.
        if meta.promoted && current.is_none() {
            let kernel = root.load(bs, st, TRIAL_IMAGE, meta.image)?;
            return Some((kernel, CANDIDATE, BootUpdate::verified(0, meta.image.hash)));
        }
    }
    // Some firmware stops servicing reads after a failed FAT flush. Keep
    // the last good image in memory before attempting any metadata write.
    let fallback = order.into_iter().find_map(|i| {
        let stable = banks[i]?;
        let kernel = root.load(bs, st, BANKS[i].1, stable.image)?;
        Some((
            kernel,
            STABLE,
            BootUpdate::verified(stable.generation, stable.image.hash),
        ))
    });
    let current_verified = fallback.as_ref().is_some_and(|(_, _, u)| {
        current
            .is_some_and(|s| u.generation == s.generation && u.active_kernel_sha256 == s.image.hash)
    });
    // The commit record supersedes any leftover tries for that same image once
    // that committed bank itself verified and loaded cleanly.
    if let Some((meta, raw)) = candidate
        && meta.tries > 0
        && !(current_verified && current.is_some_and(|s| s.image == meta.image))
        && let Some(generation) = current.map_or(0, |s| s.generation).checked_add(1)
    {
        if root.consume(meta, raw).is_none() {
            print_ascii(st, "[cranos-boot] Trial decrement unconfirmed\n");
        } else if let Some(kernel) = root.load(bs, st, TRIAL_IMAGE, meta.image) {
            if let Some((old, _, _)) = fallback {
                (bs.free_pages)(old.phys_base, (old.size / 4096) as usize);
            }
            return Some((
                kernel,
                CANDIDATE,
                BootUpdate::trial(generation, meta.image.hash, raw),
            ));
        }
    }
    if fallback.is_some() {
        print_ascii(st, "[cranos-boot] Booting verified stable kernel\n");
    }
    fallback
}
