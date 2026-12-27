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
