#[cfg(not(test))]
use crate::uefi::{ALLOCATE_ANY_PAGES, BootServices, EFI_LOADER_DATA, EFI_SUCCESS};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const PT_LOAD: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct Elf64Header {
    ident: [u8; 16],
    ty: u16,
    machine: u16,
    version: u32,
    entry: u64,
    phoff: u64,
    shoff: u64,
    flags: u32,
    ehsize: u16,
    phentsize: u16,
    phnum: u16,
    shentsize: u16,
    shnum: u16,
    shstrndx: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Elf64ProgramHeader {
    ty: u32,
    flags: u32,
    offset: u64,
    vaddr: u64,
    paddr: u64,
    filesz: u64,
    memsz: u64,
    align: u64,
}

struct Image<'a> {
    elf: &'a [u8],
    headers: &'a [u8],
    stride: usize,
    base: u64,
    size: usize,
    entry: u64,
    ordered: bool,
}

impl<'a> Image<'a> {
    fn segments(&self) -> impl Iterator<Item = Elf64ProgramHeader> + '_ {
        self.headers.chunks_exact(self.stride).filter_map(|bytes| {
            // parse checked the stride. All bit patterns represent integer fields.
            let ph = unsafe { bytes.as_ptr().cast::<Elf64ProgramHeader>().read_unaligned() };
            (ph.ty == PT_LOAD).then_some(ph)
        })
    }

    fn parse(elf: &'a [u8]) -> Result<Self, &'static str> {
        if elf.len() < size_of::<Elf64Header>() {
            return Err("kernel ELF too small");
        }
        let hdr = unsafe { elf.as_ptr().cast::<Elf64Header>().read_unaligned() };
        if hdr.ident[..4] != ELF_MAGIC || hdr.ident[4] != 2 || hdr.machine != 0x3E {
            return Err("invalid x86_64 ELF header");
        }
        let stride = hdr.phentsize as usize;
        if stride < size_of::<Elf64ProgramHeader>() {
            return Err("short program header");
        }
        let headers = elf
            .get(hdr.phoff as usize..)
            .and_then(|rest| rest.get(..stride * hdr.phnum as usize))
            .ok_or("truncated program header")?;
        let mut image = Self {
            elf,
            headers,
            stride,
            base: 0,
            size: 0,
            entry: hdr.entry,
            ordered: true,
        };
        // Validate both sides of every copy before allocating pages. A
        // rejected trial slot must leave all pages available for rollback.
        let mut base = u64::MAX;
        let mut end = 0;
        let mut ordered = true;
        let mut has_entry = false;
        for ph in image.segments() {
            if ph.filesz > ph.memsz {
                return Err("segment exceeds memory size");
            }
            if ph.memsz == 0 {
                continue;
            }
            if ph.filesz > 0
                && ph
                    .offset
                    .checked_add(ph.filesz)
                    .is_none_or(|n| n > elf.len() as u64)
            {
                return Err("segment extends past ELF end");
            }
            let limit = ph.vaddr.checked_add(ph.memsz).ok_or("vaddr overflow")?;
            has_entry |= (ph.vaddr..limit).contains(&image.entry);
            ordered &= ph.vaddr >= end;
            base = base.min(ph.vaddr);
            end = end.max(limit);
        }
        if !has_entry {
            return Err("entry outside loadable segments");
        }
        image.base = base & !0xfff;
        let limit = end.checked_add(0xfff).ok_or("kernel alignment overflow")? & !0xfff;
        image.size = usize::try_from(limit - image.base)
            .ok()
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or("kernel image too large")?;
        image.ordered = ordered;
        Ok(image)
    }

    /// The caller owns at least self.size writable bytes at dst, disjoint
    /// from the image. The validated headers remain immutable during copying.
    unsafe fn populate(&self, dst: *mut u8) {
        // Normal linker output has disjoint segments in ascending order.
        // Clear only gaps, BSS and padding. Keep zero-then-copy semantics
        // for older images with overlapping or out-of-order segments.
        let mut cursor = 0;
        if !self.ordered {
            unsafe { dst.write_bytes(0, self.size) };
        }
        for ph in self.segments().filter(|ph| ph.filesz != 0) {
            let offset = (ph.vaddr - self.base) as usize;
            let count = ph.filesz as usize;
            unsafe {
                if self.ordered {
                    dst.add(cursor).write_bytes(0, offset - cursor);
                }
                let src = self.elf.as_ptr().add(ph.offset as usize);
                dst.add(offset).copy_from_nonoverlapping(src, count);
            }
            cursor = offset + count;
        }
        if self.ordered {
            unsafe { dst.add(cursor).write_bytes(0, self.size - cursor) };
        }
    }
}

#[cfg(not(test))]
pub struct LoadedKernel {
    pub entry_virt: u64,
    pub virt_base: u64,
    pub phys_base: u64,
    pub size: u64,
}

#[cfg(not(test))]
pub fn load_kernel_elf(bs: &BootServices, elf: &[u8]) -> Result<LoadedKernel, &'static str> {
    let image = Image::parse(elf)?;
    let mut phys_base = 0u64;
    let status = (bs.allocate_pages)(
        ALLOCATE_ANY_PAGES,
        EFI_LOADER_DATA,
        image.size / 4096,
        &mut phys_base,
    );
    if status != EFI_SUCCESS {
        return Err("failed to allocate kernel pages");
    }
    unsafe { image.populate(phys_base as *mut u8) };
    Ok(LoadedKernel {
        entry_virt: image.entry,
        virt_base: image.base,
        phys_base,
        size: image.size as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<u8> {
        let mut elf = vec![0u8; 256];
        elf[..4].copy_from_slice(&ELF_MAGIC);
        elf[4] = 2;
        elf[18] = 0x3e;
        elf[24..32].copy_from_slice(&0x2003u64.to_le_bytes());
        elf[32] = 64;
        elf[54] = 56;
        elf[56] = 3;
        for (i, (address, len)) in [(0x2003u64, 3u8), (0x2080, 0), (0x3000, 2)]
            .into_iter()
            .enumerate()
        {
            let start = 64 + 56 * i;
            elf[start] = 1;
            elf[start + 8] = 240 + i as u8;
            elf[start + 16..start + 24].copy_from_slice(&address.to_le_bytes());
            elf[start + 32] = len;
            elf[start + 40] = 16;
        }
        elf[240..244].copy_from_slice(b"abcd");
        elf
    }

    fn check_copy(elf: &[u8], ordered: bool) {
        let image = Image::parse(elf).unwrap();
        assert_eq!(
            (image.base, image.size, image.ordered),
            (0x2000, 8192, ordered)
        );
        let mut ram = vec![0xa5; image.size + 2];
        unsafe { image.populate(ram.as_mut_ptr().add(1)) };
        let mut expected = vec![0; image.size + 2];
        expected[0] = 0xa5;
        expected[image.size + 1] = 0xa5;
        expected[4..7].copy_from_slice(b"abc");
        expected[4097..4099].copy_from_slice(b"cd");
        assert_eq!(ram, expected);
    }

    #[test]
    fn ordered_segments_clear_padding_holes_and_bss() {
        check_copy(&fixture(), true);
    }

    #[test]
    fn reversed_headers_preserve_the_same_image() {
        let mut elf = fixture();
        elf[64..232].rotate_left(56);
        check_copy(&elf, false);
    }

    #[test]
    fn overlapping_headers_preserve_copy_order() {
        let mut elf = fixture();
        elf[176 + 16..176 + 24].copy_from_slice(&0x2004u64.to_le_bytes());
        let image = Image::parse(&elf).unwrap();
        assert!(!image.ordered);
        let mut ram = vec![0xaa; image.size];
        unsafe { image.populate(ram.as_mut_ptr()) };
        assert_eq!(&ram[2..7], b"\0acd\0");
        assert!(ram[7..].iter().all(|&b| b == 0));
    }

    #[test]
    fn rejects_invalid_ranges_before_allocation() {
        for (index, byte) in [(54, 1), (32, 250), (64 + 40, 1), (64 + 8, 255), (24, 47)] {
            let mut elf = fixture();
            elf[index] = byte;
            assert!(Image::parse(&elf).is_err(), "at byte {index}");
        }
        let mut elf = fixture();
        elf[176 + 16..176 + 24].copy_from_slice(&(u64::MAX - 128).to_le_bytes());
        assert!(Image::parse(&elf).is_err());
        for n in 0..244 {
            assert!(Image::parse(&fixture()[..n]).is_err());
        }
    }
}
