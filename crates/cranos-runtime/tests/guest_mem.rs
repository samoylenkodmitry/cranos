use std::alloc::{Layout, alloc_zeroed, dealloc};

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::npt_plan::PAGE_2M;

struct AlignedFrame(*mut u8, Layout);

impl AlignedFrame {
    fn new() -> Self {
        let layout = Layout::from_size_align(PAGE_2M as usize, PAGE_2M as usize).unwrap();
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        Self(ptr, layout)
    }

    fn hpa(&self) -> u64 {
        self.0 as u64
    }
}

impl Drop for AlignedFrame {
    fn drop(&mut self) {
        unsafe { dealloc(self.0, self.1) };
    }
}

#[test]
fn sparse_guest_mem_crosses_non_contiguous_2m_boundaries_and_rejects_unbacked() {
    let f0 = AlignedFrame::new();
    let f1 = AlignedFrame::new();
    // Map two non-contiguous 2 MiB frames into chunks 0 and 1 of an 8 MiB virtual RAM table.
    let mem = GuestMemTable::sparse(4 * (PAGE_2M as usize));
    assert!(mem.is_sparse());
    assert_eq!(mem.chunk_count(), 4);
    assert!(!mem.is_range_backed(0, 16));

    mem.set_chunk_hpa(0, f0.hpa());
    mem.set_chunk_hpa(1, f1.hpa());
    assert!(mem.is_range_backed(0, 2 * (PAGE_2M as usize)));
    assert!(!mem.is_range_backed(PAGE_2M, 2 * (PAGE_2M as usize)));

    // Write 16 bytes straddling the exact 2 MiB chunk boundary (chunk 0 tail -> chunk 1 head).
    let boundary = PAGE_2M - 6;
    let payload: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    assert!(unsafe { mem.write_bytes(boundary, &payload) });

    // Unaligned u64 read/write straddling the 2 MiB boundary preserves exact byte order.
    let mut readback = [0u8; 16];
    assert!(unsafe { mem.read_bytes(boundary, &mut readback) });
    assert_eq!(readback, payload);
    assert_eq!(
        unsafe { mem.read_u64(PAGE_2M - 4) },
        Some(u64::from_le_bytes([3, 4, 5, 6, 7, 8, 9, 10]))
    );
    assert!(unsafe { mem.write_u64(PAGE_2M - 3, 0x1122_3344_5566_7788) });
    assert_eq!(
        unsafe { mem.read_u64(PAGE_2M - 3) },
        Some(0x1122_3344_5566_7788)
    );

    // Clearing chunk 1 makes accesses touching chunk 1 fail closed while chunk 0 remains valid.
    assert_eq!(mem.clear_chunk_hpa(1), f1.hpa());
    assert!(!mem.is_range_backed(boundary, 16));
    assert_eq!(unsafe { mem.read_u64(PAGE_2M - 4) }, None);
    assert!(unsafe { mem.read_u8(PAGE_2M - 1) }.is_some());
    assert!(unsafe { mem.read_u8(PAGE_2M) }.is_none());
}

#[test]
fn a_write_never_reaches_a_piece_of_the_stored_guest() {
    let (stored, own, copy) = (AlignedFrame::new(), AlignedFrame::new(), AlignedFrame::new());
    let mem = GuestMemTable::sparse(4 * (PAGE_2M as usize));
    mem.set_chunk_hpa(0, own.hpa());
    mem.set_shared_chunk_hpa(1, stored.hpa());
    let at = PAGE_2M + 4096;

    // A read works as before.
    unsafe { (stored.hpa() as *mut u8).add(4096).write(7) };
    assert_eq!(unsafe { mem.read_u8(at) }, Some(7));
    assert_eq!(mem.chunk_hpa(1), Some(stored.hpa()));
    assert_eq!(mem.translate_chunk(at, 1), Some((stored.hpa() + 4096, 1)));
    assert!(mem.is_range_backed(0, 2 * PAGE_2M as usize) && !mem.is_split(1));

    // Each kind of write fails, also when only its end lies in the shared piece.
    let edge = PAGE_2M - 1;
    let writes = |at: u64| unsafe {
        [
            mem.write_u16(at, !0),
            mem.write_u32(at, !0),
            mem.write_u64(at, !0),
            mem.write_bytes(at, &[1; 64]),
            mem.zero_range(at, 64),
            mem.visit_for_write(at, 64, |_, _| true),
        ]
    };
    for refused in [at, edge] {
        assert_eq!(writes(refused), [false; 6]);
    }
    assert!(!unsafe { mem.write_u8(at, 1) } && mem.translate_for_write(at, 1).is_none());
    let bytes = unsafe { core::slice::from_raw_parts(stored.hpa() as *const u8, PAGE_2M as usize) };
    assert_eq!(bytes.iter().map(|&byte| byte as u32).sum::<u32>(), 7, "a write came through");

    // The copy of the container takes writes.
    mem.set_chunk_hpa(1, copy.hpa());
    for allowed in [at, edge] {
        assert_eq!(writes(allowed), [true; 6]);
    }
    assert_eq!(mem.translate_for_write(at, 1), Some((copy.hpa() + 4096, 1)));

    // A piece goes back without its mark. The owner of a split piece looks at each page.
    mem.set_shared_chunk_hpa(1, stored.hpa());
    assert!(mem.split_chunk(1) && mem.is_split(1));
    mem.set_page_hpa(1, 1, copy.hpa());
    assert_eq!(mem.translate_for_write(at, 1), Some((copy.hpa(), 1)));
    assert_eq!(mem.page_hpa(1, 0), Some(stored.hpa()));
    mem.set_shared_chunk_hpa(1, stored.hpa());
    assert_eq!(mem.clear_chunk_hpa(1), stored.hpa());
    assert!(!mem.is_range_backed(at, 1));
}
