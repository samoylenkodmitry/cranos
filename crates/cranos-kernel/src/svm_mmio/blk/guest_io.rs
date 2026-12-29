use alloc::vec::Vec;

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::start_record::StartRecord;
use cranos_runtime::virtio_blk;

#[inline]
unsafe fn write_guest_part(mem: &GuestMemTable, gpa: u64, part: &[u8]) -> bool {
    #[cfg(not(test))]
    {
        const BLK_NT_MIN: usize = 32 * 1024;
        unsafe { crate::mem::write_guest_bytes_nt(mem, gpa, part, BLK_NT_MIN) }
    }
    #[cfg(test)]
    unsafe {
        mem.write_bytes(gpa, part)
    }
}

// Copies the next `data` of a request into its places in the memory of the guest. `record` gets
// the time of the copy. After the first picture nobody reads the clock.
pub(super) unsafe fn put<'d>(
    request: &virtio_blk::Request,
    data: impl IntoIterator<Item = &'d [u8]> + Clone,
    mem: &GuestMemTable,
    record: Option<&StartRecord>,
) -> bool {
    let record = record.filter(|record| !record.is_over());
    let clock = || record.map_or(0, |_| crate::cpu::now_nanos());
    let began = clock();
    let len = data.clone().into_iter().map(<[u8]>::len).sum();
    let mut places = request.memory(len);
    let mut place = (0, 0);
    let ok = data.into_iter().all(|mut data| {
        while !data.is_empty() {
            if place.1 == 0 {
                let Some(next) = places.next() else {
                    return false;
                };
                place = next;
            }
            let (part, rest) = data.split_at(data.len().min(place.1));
            if !unsafe { write_guest_part(mem, place.0, part) } {
                return false;
            }
            place = (place.0 + part.len() as u64, place.1 - part.len());
            data = rest;
        }
        true
    });
    if let Some(record) = record {
        record.copied(0, clock().saturating_sub(began));
    }
    ok
}

pub(super) unsafe fn put_sparse(
    request: &virtio_blk::Request,
    mut written: &[u8],
    mut zero_len: usize,
    mem: &GuestMemTable,
    record: Option<&StartRecord>,
) -> bool {
    let record = record.filter(|record| !record.is_over());
    let clock = || record.map_or(0, |_| crate::cpu::now_nanos());
    let began = clock();
    let total = written.len().saturating_add(zero_len);
    let mut ok = true;
    for (mut addr, mut avail) in request.memory(total) {
        if !written.is_empty() {
            let take = written.len().min(avail);
            let (part, rest) = written.split_at(take);
            if !unsafe { write_guest_part(mem, addr, part) } {
                ok = false;
                break;
            }
            written = rest;
            addr += take as u64;
            avail -= take;
        }
        if avail > 0 && zero_len > 0 {
            let take = zero_len.min(avail);
            if !unsafe { mem.zero_range(addr, take) } {
                ok = false;
                break;
            }
            zero_len -= take;
        }
    }
    ok &= written.is_empty() && zero_len == 0;
    if let Some(record) = record {
        record.copied(0, clock().saturating_sub(began));
    }
    ok
}

pub(super) unsafe fn get(
    request: &virtio_blk::Request,
    len: usize,
    mem: &GuestMemTable,
) -> Option<Vec<u8>> {
    let mut data = alloc::vec![0; len];
    let mut rest = data.as_mut_slice();
    for (addr, len) in request.memory(len) {
        let (part, next) = core::mem::take(&mut rest).split_at_mut(len);
        rest = next;
        if !unsafe { mem.read_bytes(addr, part) } {
            return None;
        }
    }
    Some(data)
}
