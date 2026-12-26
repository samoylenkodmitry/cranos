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

unsafe fn walk(mem: &GuestMemTable, cr3: u64, gva: u64, required: u64) -> Result<u64, Miss> {
    let mut table = cr3 & ADDR_MASK;
    for shift in [39, 30, 21, 12] {
        let entry =
            unsafe { mem.read_u64(table + ((gva >> shift) & 0x1FF) * 8) }.ok_or(Miss::Memory)?;
        if entry & required != required {
            return Err(Miss::Entry {
                present: entry & PRESENT != 0,
            });
        }
        if shift == 12 || (shift < 39 && entry & LARGE != 0) {
            let offset = (1u64 << shift) - 1;
            return Ok((entry & ADDR_MASK & !offset) | (gva & offset));
        }
        table = entry & ADDR_MASK;
    }
    unreachable!()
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

// Calls `copy(gpa, offset, len)` for each page of the range.
unsafe fn each_page(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
    access: Access,
    mut copy: impl FnMut(u64, usize, usize) -> bool,
) -> Result<(), CopyError> {
    if gva
        .checked_add(len as u64)
        .is_none_or(|end| end >= USER_END)
    {
        return Err(CopyError::Address);
    }
    let mut done = 0;
    while done < len {
        let va = gva + done as u64;
        let take = (len - done).min(4096 - (va as usize & 4095));
        let gpa = unsafe { user_gpa(mem, cr3, va, access)? };
        if !copy(gpa, done, take) {
            return Err(CopyError::Address);
        }
        done += take;
    }
    Ok(())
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
    let len = dst.len();
    unsafe {
        each_page(mem, cr3, gva, len, Access::Read, |gpa, at, take| {
            mem.read_bytes(gpa, &mut dst[at..at + take])
        })
    }
}

/// Copies to a program. A failed copy leaves a part of `src` in the guest.
///
/// # Safety
/// See [`any_gpa`].
pub unsafe fn write(mem: &GuestMemTable, cr3: u64, gva: u64, src: &[u8]) -> Result<(), CopyError> {
    unsafe {
        each_page(mem, cr3, gva, src.len(), Access::Write, |gpa, at, take| {
            mem.write_bytes(gpa, &src[at..at + take])
        })
    }
}
