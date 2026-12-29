//! Copies between the host and the memory of a guest program.
//!
//! The guest kernel can take a page away from a program at any time, for example to move it. An
//! instruction of the program then raises a page fault, and the kernel repeats the instruction with
//! the page in place. A hypercall gets the same treatment through [`PageFault`].

use crate::guest_mem::GuestMemTable;

const PRESENT: u64 = 1;
const WRITABLE: u64 = 1 << 1;
const USER: u64 = 1 << 2;
const LARGE: u64 = 1 << 7;
const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;
const USER_END: u64 = 1 << 47;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
}

/// Which virtual address privilege scope a guest memory transfer validates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Guest user-mode memory (`< 1 << 47`, requiring `PRESENT | USER`).
    User,
    /// Any mapped guest virtual address (requiring `PRESENT`, matching [`any_gpa`]).
    Any,
}

/// The `#PF` of a program instruction with the same access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageFault {
    pub address: u64,
    pub error_code: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyError {
    /// The page tables deny the access at the moment. The guest kernel can resolve that.
    Page(PageFault),
    /// The range leaves the user half, or a page has no memory. A repeat gives the same result.
    Address,
}

enum Miss {
    // A page table entry lacks a needed bit.
    Entry { present: bool },
    // The guest RAM behind a page table is missing.
    Memory,
}

#[derive(Clone, Copy)]
struct CachedPd {
    pd_key: u64,
    pt_pa: u64,
}

struct PageWalkCache {
    cr3: u64,
    last_pd: Option<CachedPd>,
}

impl PageWalkCache {
    const fn new(cr3: u64) -> Self {
        Self { cr3, last_pd: None }
    }

    #[inline]
    unsafe fn translate_span(
        &mut self,
        mem: &GuestMemTable,
        gva: u64,
        required: u64,
    ) -> Result<(u64, usize), Miss> {
        let pd_key = gva >> 21;
        let pt_pa = if let Some(cached) = self.last_pd
            && cached.pd_key == pd_key
        {
            cached.pt_pa
        } else {
            let mut table = self.cr3 & ADDR_MASK;
            for shift in [39, 30, 21] {
                let entry = unsafe { mem.read_u64(table + ((gva >> shift) & 0x1FF) * 8) }
                    .ok_or(Miss::Memory)?;
                if entry & required != required {
                    return Err(Miss::Entry {
                        present: entry & PRESENT != 0,
                    });
                }
                if shift < 39 && entry & LARGE != 0 {
                    let page_size = 1u64 << shift;
                    let mask = page_size - 1;
                    let gpa = (entry & ADDR_MASK & !mask) | (gva & mask);
                    let rem = (page_size - (gva & mask)) as usize;
                    return Ok((gpa, rem));
                }
                table = entry & ADDR_MASK;
            }
            self.last_pd = Some(CachedPd {
                pd_key,
                pt_pa: table,
            });
            table
        };

        let entry =
            unsafe { mem.read_u64(pt_pa + ((gva >> 12) & 0x1FF) * 8) }.ok_or(Miss::Memory)?;
        if entry & required != required {
            return Err(Miss::Entry {
                present: entry & PRESENT != 0,
            });
        }
        let gpa = (entry & ADDR_MASK) | (gva & 0xFFF);
        let rem = 4096 - (gva as usize & 4095);
        Ok((gpa, rem))
    }

    // Calls `copy(gpa, offset, len)` for each contiguous page/huge-page span of the range, reusing
    // the 2 MiB page-directory translation across adjacent 4 KiB pages.
    unsafe fn each_span(
        &mut self,
        mem: &GuestMemTable,
        gva: u64,
        len: usize,
        access: Access,
        scope: Scope,
        mut copy: impl FnMut(u64, usize, usize) -> bool,
    ) -> Result<(), CopyError> {
        let Some(end) = gva.checked_add(len as u64) else {
            return Err(CopyError::Address);
        };
        if scope == Scope::User && end >= USER_END {
            return Err(CopyError::Address);
        }
        let write = if access == Access::Write { WRITABLE } else { 0 };
        let user = if scope == Scope::User { USER } else { 0 };
        let required = PRESENT | user | write;
        let mut done = 0;
        while done < len {
            let va = gva + done as u64;
            let (gpa, span_rem) =
                unsafe { self.translate_span(mem, va, required) }.map_err(|miss| match miss {
                    Miss::Entry { present } => CopyError::Page(PageFault {
                        address: va,
                        error_code: (user | write | u64::from(present)) as u32,
                    }),
                    Miss::Memory => CopyError::Address,
                })?;
            let take = (len - done).min(span_rem);
            if !copy(gpa, done, take) {
                return Err(CopyError::Address);
            }
            done += take;
        }
        Ok(())
    }
}

unsafe fn walk(mem: &GuestMemTable, cr3: u64, gva: u64, required: u64) -> Result<u64, Miss> {
    let mut cache = PageWalkCache::new(cr3);
    unsafe { cache.translate_span(mem, gva, required) }.map(|(gpa, _)| gpa)
}

/// Translates an address of the guest kernel or of a program.
///
/// # Safety
/// The backed memory of `mem` must be valid. This holds for each function of this module.
pub unsafe fn any_gpa(mem: &GuestMemTable, cr3: u64, gva: u64) -> Option<u64> {
    unsafe { walk(mem, cr3, gva, PRESENT) }.ok()
}

/// Translates an address of a program for `access`.
///
/// # Safety
/// See [`any_gpa`].
pub unsafe fn user_gpa(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    access: Access,
) -> Result<u64, CopyError> {
    if gva >= USER_END {
        return Err(CopyError::Address);
    }
    let write = if access == Access::Write { WRITABLE } else { 0 };
    unsafe { walk(mem, cr3, gva, PRESENT | USER | write) }.map_err(|miss| match miss {
        Miss::Entry { present } => CopyError::Page(PageFault {
            address: gva,
            error_code: (USER | write | u64::from(present)) as u32,
        }),
        Miss::Memory => CopyError::Address,
    })
}

/// Copies from a program. A failed copy leaves `dst` partly filled.
///
/// # Safety
/// See [`any_gpa`].
pub unsafe fn read(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    dst: &mut [u8],
) -> Result<(), CopyError> {
    let mut cache = PageWalkCache::new(cr3);
    let len = dst.len();
    unsafe {
        cache.each_span(mem, gva, len, Access::Read, Scope::User, |gpa, at, take| {
            mem.read_bytes(gpa, &mut dst[at..at + take])
        })
    }
}

/// Geometry of a 2D strided rectangle in guest virtual memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StridedLayout {
    pub gva: u64,
    pub stride: usize,
    pub row_bytes: usize,
    pub rows: usize,
}

/// Copies a 2D pixel rectangle (`rows` rows of `row_bytes`, separated by `stride` bytes in guest
/// memory) tightly into `dst`, coalescing into one contiguous transfer when `stride == row_bytes`
/// and reusing the 2 MiB page-directory translation across all rows.
///
/// # Safety
/// See [`any_gpa`].
pub unsafe fn read_strided(
    mem: &GuestMemTable,
    cr3: u64,
    layout: StridedLayout,
    dst: &mut [u8],
    scope: Scope,
) -> Result<(), CopyError> {
    let StridedLayout {
        gva,
        stride,
        row_bytes,
        rows,
    } = layout;
    let Some(total) = row_bytes.checked_mul(rows) else {
        return Err(CopyError::Address);
    };
    if stride < row_bytes || dst.len() != total {
        return Err(CopyError::Address);
    }
    if total == 0 {
        return Ok(());
    }
    if stride.checked_mul(rows).is_none() {
        return Err(CopyError::Address);
    }
    let mut cache = PageWalkCache::new(cr3);
    if stride == row_bytes {
        return unsafe {
            cache.each_span(mem, gva, total, Access::Read, scope, |gpa, at, take| {
                mem.read_bytes(gpa, &mut dst[at..at + take])
            })
        };
    }
    for y in 0..rows {
        let Some(row_gva) = gva.checked_add((y * stride) as u64) else {
            return Err(CopyError::Address);
        };
        let row_dst = &mut dst[y * row_bytes..(y + 1) * row_bytes];
        unsafe {
            cache.each_span(
                mem,
                row_gva,
                row_bytes,
                Access::Read,
                scope,
                |gpa, at, take| mem.read_bytes(gpa, &mut row_dst[at..at + take]),
            )?;
        }
    }
    Ok(())
}

/// Copies to a program. A failed copy leaves a part of `src` in the guest.
///
/// # Safety
/// See [`any_gpa`].
pub unsafe fn write(mem: &GuestMemTable, cr3: u64, gva: u64, src: &[u8]) -> Result<(), CopyError> {
    let mut cache = PageWalkCache::new(cr3);
    unsafe {
        cache.each_span(
            mem,
            gva,
            src.len(),
            Access::Write,
            Scope::User,
            |gpa, at, take| mem.write_bytes(gpa, &src[at..at + take]),
        )
    }
}
