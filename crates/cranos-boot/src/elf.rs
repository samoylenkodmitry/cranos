#[cfg(not(test))]
use crate::uefi::{ALLOCATE_ANY_PAGES, BootServices, EFI_LOADER_DATA, EFI_SUCCESS};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const PT_LOAD: u32 = 1;
const ELF64_HDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;

#[derive(Clone, Copy)]
struct Elf64ProgramHeader {
    offset: u64,
    vaddr: u64,
    filesz: u64,
    memsz: u64,
}

#[inline]
fn read_le_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_le_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_le_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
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
            // `parse` checked `stride >= ELF64_PHDR_SIZE`.
            let ty = read_le_u32(bytes, 0);
            (ty == PT_LOAD).then(|| Elf64ProgramHeader {
                offset: read_le_u64(bytes, 8),
                vaddr: read_le_u64(bytes, 16),
                filesz: read_le_u64(bytes, 32),
                memsz: read_le_u64(bytes, 40),
            })
        })
    }

    fn parse(elf: &'a [u8]) -> Result<Self, &'static str> {
        if elf.len() < ELF64_HDR_SIZE {
            return Err("kernel ELF too small");
        }
        let machine = read_le_u16(elf, 18);
        if elf[..4] != ELF_MAGIC || elf[4] != 2 || machine != 0x3E {
            return Err("invalid x86_64 ELF header");
        }
        let entry = read_le_u64(elf, 24);
        let phoff = read_le_u64(elf, 32);
        let stride = usize::from(read_le_u16(elf, 54));
        let phnum = usize::from(read_le_u16(elf, 56));
        if stride < ELF64_PHDR_SIZE {
            return Err("short program header");
        }
        let headers = elf
            .get(phoff as usize..)
            .and_then(|rest| rest.get(..stride * phnum))
            .ok_or("truncated program header")?;
        let mut image = Self {
            elf,
            headers,
            stride,
            base: 0,
            size: 0,
            entry,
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

    // The caller owns at least self.size writable bytes at dst, disjoint
    // from the image. The validated headers remain immutable during copying.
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
                if self.ordered && offset > cursor {
                    dst.add(cursor).write_bytes(0, offset - cursor);
                }
                let src = self.elf.as_ptr().add(ph.offset as usize);
                dst.add(offset).copy_from_nonoverlapping(src, count);
            }
            cursor = offset + count;
        }
        if self.ordered && self.size > cursor {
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
#[path = "tests/elf_tests.rs"]
mod tests;
