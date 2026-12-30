use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::unified_vfs::{
    GrantId, HandleId, OpId, write_dir_entries_json_into, write_handle_json_into,
};

use super::backend::KernelUnifiedBackend;
use super::volumes::{UNIFIED_VFS, push_u64, sync_live_volumes};

pub(crate) fn open_handle_json(
    grant_id: u64,
    consumer: &str,
    virtual_path: &str,
) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut backend = KernelUnifiedBackend;
    let mut out = String::with_capacity(256);
    match svc.open_handle(&mut backend, GrantId(grant_id), consumer, virtual_path) {
        Ok(handle) => {
            write_handle_json_into(&mut out, &handle);
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn list_handle_json(handle_id: u64, consumer: &str) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut backend = KernelUnifiedBackend;
    let mut out = String::with_capacity(256);
    match svc.list_handle(&mut backend, HandleId(handle_id), consumer) {
        Ok(entries) => {
            write_dir_entries_json_into(&mut out, &entries);
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn read_handle_bytes(
    handle_id: u64,
    consumer: &str,
    offset: u64,
    max_bytes: usize,
) -> Result<Vec<u8>, (&'static str, String)> {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut backend = KernelUnifiedBackend;
    svc.read_handle(
        &mut backend,
        HandleId(handle_id),
        consumer,
        offset,
        max_bytes,
    )
    .map(|(bytes, _)| bytes)
    .map_err(|err| {
        let mut out = String::with_capacity(160);
        err.write_json_into(&mut out);
        (err.http_status(), out)
    })
}

pub(crate) fn begin_op_json(handle_id: u64, consumer: &str) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut out = String::with_capacity(96);
    match svc.begin_op(HandleId(handle_id), consumer) {
        Ok(op_id) => {
            out.push_str("{\"ok\":true,\"op_id\":\"");
            push_u64(&mut out, op_id.0);
            out.push_str("\"}\n");
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn cancel_op_json(op_id: u64) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    let mut out = String::with_capacity(96);
    match svc.cancel_op(OpId(op_id)) {
        Ok(()) => {
            out.push_str("{\"ok\":true,\"cancelled\":true,\"op_id\":\"");
            push_u64(&mut out, op_id);
            out.push_str("\"}\n");
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn finish_op_bytes(
    op_id: u64,
    consumer: &str,
    offset: u64,
    max_bytes: usize,
) -> Result<Vec<u8>, (&'static str, String)> {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut backend = KernelUnifiedBackend;
    svc.finish_op_read(&mut backend, OpId(op_id), consumer, offset, max_bytes)
        .map(|(bytes, _)| bytes)
        .map_err(|err| {
            let mut out = String::with_capacity(160);
            err.write_json_into(&mut out);
            (err.http_status(), out)
        })
}

pub(crate) fn mount_list_json(
    grant_id: u64,
    consumer: &str,
    mount_path: &str,
) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut backend = KernelUnifiedBackend;
    let mut out = String::with_capacity(256);
    match svc.unified_mount_list(&mut backend, GrantId(grant_id), consumer, mount_path) {
        Ok(entries) => {
            write_dir_entries_json_into(&mut out, &entries);
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn mount_read_bytes(
    grant_id: u64,
    consumer: &str,
    mount_path: &str,
    offset: u64,
    max_bytes: usize,
) -> Result<Vec<u8>, (&'static str, String)> {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut backend = KernelUnifiedBackend;
    svc.unified_mount_read(
        &mut backend,
        GrantId(grant_id),
        consumer,
        mount_path,
        offset,
        max_bytes,
    )
    .map(|(bytes, _)| bytes)
    .map_err(|err| {
        let mut out = String::with_capacity(160);
        err.write_json_into(&mut out);
        (err.http_status(), out)
    })
}
