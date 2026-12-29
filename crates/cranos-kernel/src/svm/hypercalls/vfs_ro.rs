use cranos_runtime::guest_mem::GuestMemTable;

use super::guest_io::{read_guest_user_bytes, write_guest_user_bytes};

pub(crate) struct DecodedVfsHypercall {
    pub(crate) max_payload: usize,
    pub(crate) reply_magic: u32,
    pub(crate) decoded: Result<(u32, cranos_runtime::vfs_bridge::Vfs2Request), i16>,
}

pub(crate) unsafe fn decode_vfs_ro_hypercall(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Option<DecodedVfsHypercall> {
    if !crate::vfs_ro::is_authorized(id) {
        return None;
    }
    if !(cranos_runtime::vfs_bridge::HEADER_BYTES
        ..=cranos_runtime::vfs_bridge::MAX_VFS_BULK_BUF_BYTES)
        .contains(&len)
    {
        return None;
    }
    let max_payload = len - cranos_runtime::vfs_bridge::HEADER_BYTES;
    let mut hdr_in = [0u8; cranos_runtime::vfs_bridge::HEADER_BYTES];
    unsafe {
        read_guest_user_bytes(mem, cr3, gva, &mut hdr_in)?;
    }
    let magic_in = u32::from_le_bytes([hdr_in[0], hdr_in[1], hdr_in[2], hdr_in[3]]);
    let reply_magic = if magic_in == cranos_runtime::vfs_bridge::VFS2_MAGIC {
        cranos_runtime::vfs_bridge::VFS2_MAGIC
    } else {
        cranos_runtime::vfs_bridge::VFS_MAGIC
    };
    let req_payload_len =
        u32::from_le_bytes([hdr_in[20], hdr_in[21], hdr_in[22], hdr_in[23]]) as usize;
    let req_total = cranos_runtime::vfs_bridge::HEADER_BYTES.saturating_add(req_payload_len);

    let decoded =
        if req_payload_len <= cranos_runtime::vfs_bridge::MAX_VFS_PATH_BYTES && req_total <= len {
            let mut stack_buf = [0u8; cranos_runtime::vfs_bridge::HEADER_BYTES
                + cranos_runtime::vfs_bridge::MAX_VFS_PATH_BYTES];
            stack_buf[..cranos_runtime::vfs_bridge::HEADER_BYTES].copy_from_slice(&hdr_in);
            if req_payload_len > 0 {
                unsafe {
                    read_guest_user_bytes(
                        mem,
                        cr3,
                        gva + cranos_runtime::vfs_bridge::HEADER_BYTES as u64,
                        &mut stack_buf[cranos_runtime::vfs_bridge::HEADER_BYTES..req_total],
                    )?;
                }
            }
            cranos_runtime::vfs_bridge::decode_request_v2(&stack_buf[..req_total], max_payload)
        } else if req_payload_len <= max_payload && req_total <= len {
            let mut heap_buf = alloc::vec![0u8; req_total];
            heap_buf[..cranos_runtime::vfs_bridge::HEADER_BYTES].copy_from_slice(&hdr_in);
            unsafe {
                read_guest_user_bytes(
                    mem,
                    cr3,
                    gva + cranos_runtime::vfs_bridge::HEADER_BYTES as u64,
                    &mut heap_buf[cranos_runtime::vfs_bridge::HEADER_BYTES..req_total],
                )?;
            }
            cranos_runtime::vfs_bridge::decode_request_v2(&heap_buf, max_payload)
        } else {
            Err(cranos_runtime::vfs_bridge::STATUS_EINVAL)
        };
    Some(DecodedVfsHypercall {
        max_payload,
        reply_magic,
        decoded,
    })
}

pub(crate) unsafe fn write_vfs_ro_reply(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    max_payload: usize,
    out_magic: u32,
    reply: &crate::vfs_ro::VfsReply,
) -> Option<u64> {
    let take = reply.payload.len().min(max_payload);
    let hdr = cranos_runtime::vfs_bridge::encode_reply_header_v2(
        cranos_runtime::vfs_bridge::VfsReplyHeader {
            magic: out_magic,
            op: reply.op,
            status: reply.status,
            arg0: reply.arg0,
            arg1: reply.arg1,
            payload_len: take,
            aux0: reply.aux0,
            aux1: reply.aux1,
        },
    );
    unsafe {
        write_guest_user_bytes(mem, cr3, gva, &hdr)?;
        if take > 0 {
            write_guest_user_bytes(
                mem,
                cr3,
                gva + cranos_runtime::vfs_bridge::HEADER_BYTES as u64,
                &reply.payload[..take],
            )?;
        }
    }
    Some(0)
}

pub(crate) unsafe fn handle_vfs_ro_hypercall(
    id: cranos_runtime::surface::Binding,
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    len: usize,
) -> Option<u64> {
    let DecodedVfsHypercall {
        max_payload,
        reply_magic,
        decoded,
    } = unsafe { decode_vfs_ro_hypercall(id, mem, cr3, gva, len)? };
    let (out_magic, reply) = match decoded {
        Ok((m, req)) => (m, crate::vfs_ro::handle_rpc_v2(id, req, max_payload)),
        Err(status) => (
            reply_magic,
            crate::vfs_ro::VfsReply {
                op: 0,
                status,
                arg0: 0,
                arg1: 0,
                aux0: 0,
                aux1: 0,
                payload: alloc::vec::Vec::new(),
            },
        ),
    };
    unsafe { write_vfs_ro_reply(mem, cr3, gva, max_payload, out_magic, &reply) }
}
