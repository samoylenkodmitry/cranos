use cranos_runtime::guest_mem::GuestMemTable;

pub(crate) unsafe fn handle_gpu_svc_send(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Option<u64> {
    const MAX_MSG: usize =
        cranos_runtime::gpu_protocol::HEADER_BYTES + cranos_runtime::gpu_protocol::MAX_PAYLOAD;
    if len == 0 || len > MAX_MSG || gva.checked_add(len as u64)? >= (1u64 << 47) {
        return None;
    }
    let mut segs = [(0usize, 0usize); 260];
    let mut count = 0usize;
    let mut off = 0usize;
    while off < len {
        let va = gva + off as u64;
        let page_rem = 4096usize - ((va as usize) & 4095);
        let take = (len - off).min(page_rem);
        let gpa = unsafe { crate::svm_mmio::user_read_gpa(mem, cr3, va)? };
        let (host_u64, avail) = mem.translate_chunk(gpa, take)?;
        if avail < take {
            return None;
        }
        let host = host_u64 as usize;
        if count > 0 && segs[count - 1].0 + segs[count - 1].1 == host {
            segs[count - 1].1 += take;
        } else {
            if count >= segs.len() {
                return None;
            }
            segs[count] = (host, take);
            count += 1;
        }
        off += take;
    }
    crate::gpu_bridge::enable_service_hypercall();
    let was_ready = crate::gpu_bridge::is_service_ready();
    if let Err(err) = unsafe { crate::gpu_bridge::push_service_rx_raw(&segs[..count]) } {
        crate::kprintln!("[gpu-service] hypercall rx decode error: {err}");
    } else if !was_ready && crate::gpu_bridge::is_service_ready() {
        crate::kprintln!("[gpu-service] OP_HELLO ready on direct hypercall");
    }
    while let Some(err) = crate::gpu_bridge::take_last_error() {
        crate::kprintln!("[venus-bridge] {err}");
    }
    Some(len as u64)
}

pub(crate) unsafe fn handle_gpu_svc_recv(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    cap: usize,
    flags: u64,
) -> Option<u64> {
    crate::gpu_bridge::enable_service_hypercall();
    if flags == 1 && cap == 0 {
        return Some(if crate::gpu_bridge::arm_service_hypercall_wake() {
            0
        } else {
            1
        });
    }
    if flags != 0 {
        return None;
    }
    if cap == 0 {
        return Some(0);
    }
    let cap = cap.min(65_536);
    if gva.checked_add(cap as u64)? >= (1u64 << 47) {
        return None;
    }
    let mut segs = [(0usize, 0usize); 17];
    let mut count = 0usize;
    let mut off = 0usize;
    while off < cap {
        let va = gva + off as u64;
        let page_rem = 4096usize - ((va as usize) & 4095);
        let take = (cap - off).min(page_rem);
        let gpa = unsafe { crate::svm_mmio::user_write_gpa(mem, cr3, va)? };
        let (host_u64, avail) = mem.translate_for_write(gpa, take)?;
        if avail < take {
            return None;
        }
        let host = host_u64 as usize;
        if count > 0 && segs[count - 1].0 + segs[count - 1].1 == host {
            segs[count - 1].1 += take;
        } else {
            if count >= segs.len() {
                return None;
            }
            segs[count] = (host, take);
            count += 1;
        }
        off += take;
    }
    let copied = unsafe { crate::gpu_bridge::drain_service_tx_into_raw(&segs[..count]) };
    Some(copied as u64)
}
