use crate::vtx::ept::VmArenaGuard;

pub(in crate::vtx) fn read_arena_u64(arena: &VmArenaGuard, gpa: u64) -> Option<u64> {
    let off = usize::try_from(gpa).ok()?;
    let end = off.checked_add(8)?;
    if end > arena.size_bytes {
        return None;
    }
    let ptr = (arena.phys_addr() + gpa) as *const u8;
    let mut buf = [0u8; 8];
    unsafe {
        core::ptr::copy_nonoverlapping(ptr, buf.as_mut_ptr(), 8);
    }
    Some(u64::from_le_bytes(buf))
}
