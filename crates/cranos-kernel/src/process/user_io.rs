use cranos_runtime::kernel_net_process_hotpath::user_range_covered_with;

use super::space::Space;

impl Space {
    pub(crate) fn read_user_into(&self, va: u64, len: usize, out: &mut Vec<u8>) -> bool {
        out.clear();
        if len == 0 {
            return true;
        }
        let Some(end) = va.checked_add(len as u64) else {
            return false;
        };
        if out.capacity() < len && out.try_reserve_exact(len).is_err() {
            return false;
        }
        let mut cur = va;
        while cur < end {
            let Some(region) = self
                .regions
                .iter()
                .find(|r| cur >= r.va && cur < r.va + r.pages.len as u64)
            else {
                out.clear();
                return false;
            };
            let reg_off = (cur - region.va) as usize;
            let avail = region.pages.len - reg_off;
            let take = avail.min((end - cur) as usize);
            out.extend_from_slice(&region.pages.bytes_ref()[reg_off..reg_off + take]);
            cur += take as u64;
        }
        true
    }

    pub(crate) fn read_user(&self, va: u64, len: usize) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        self.read_user_into(va, len, &mut out).then_some(out)
    }

    pub(crate) fn user_writable(&self, va: u64, len: usize) -> bool {
        user_range_covered_with(va, len, |cur| {
            self.regions
                .iter()
                .find(|r| r.writable && cur >= r.va && cur < r.va + r.pages.len as u64)
                .map(|r| (r.va, r.pages.len))
        })
    }

    pub(crate) fn write_user(&mut self, va: u64, src: &[u8]) -> bool {
        if src.is_empty() {
            return true;
        }
        let Some(end) = va.checked_add(src.len() as u64) else {
            return false;
        };
        if let Some(region) = self
            .regions
            .iter_mut()
            .find(|r| r.writable && va >= r.va && end <= r.va.saturating_add(r.pages.len as u64))
        {
            let reg_off = (va - region.va) as usize;
            region.pages.bytes()[reg_off..reg_off + src.len()].copy_from_slice(src);
            return true;
        }
        if !self.user_writable(va, src.len()) {
            return false;
        }
        let mut cur = va;
        let mut off = 0usize;
        while cur < end {
            let idx = self
                .regions
                .iter()
                .position(|r| r.writable && cur >= r.va && cur < r.va + r.pages.len as u64)
                .expect("validated writable region");
            let reg_off = (cur - self.regions[idx].va) as usize;
            let avail = self.regions[idx].pages.len - reg_off;
            let take = avail.min(src.len() - off);
            self.regions[idx].pages.bytes()[reg_off..reg_off + take]
                .copy_from_slice(&src[off..off + take]);
            cur += take as u64;
            off += take;
        }
        true
    }
}
