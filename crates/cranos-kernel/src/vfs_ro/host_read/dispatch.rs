use alloc::vec::Vec;

use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::vfs_ancestor_folder;
use cranos_runtime::vfs_bridge::{
    FLAG_IS_DIR, HostVfsTarget, STATUS_EACCES, STATUS_EINVAL, STATUS_EISDIR, STATUS_OK,
    ScopedAccess, ScopedVfsTarget, Vfs2Request, VfsStatFs, pack_readdir_page,
};

use super::super::forward::VfsReply;
use super::super::leases::SessionSnapshot;
use super::scoped::list_scoped;
use super::targets::{list_host_target, read_host_target, stat_host_target};

pub(super) fn check_direct_read(acc: &ScopedAccess) -> Result<(), i16> {
    let ScopedVfsTarget::Host(HostVfsTarget::Ext4 { path, .. }) = &acc.target else {
        return Ok(());
    };
    let folder = vfs_ancestor_folder(path, acc.below);
    if acc.below > 0 && crate::ext4::leaves(path, folder) {
        Err(STATUS_EACCES)
    } else {
        Ok(())
    }
}

fn stat_on_host(acc: &ScopedAccess) -> Result<(bool, u64), i16> {
    match &acc.target {
        ScopedVfsTarget::Host(target) => {
            check_direct_read(acc)?;
            stat_host_target(target)
        }
        _ => Ok((true, 0)),
    }
}

pub(in super::super) fn read_on_host(
    snap: Option<&SessionSnapshot>,
    acc: &ScopedAccess,
    req: Vfs2Request,
    max_pay: usize,
) -> VfsReply {
    let op = req.opcode();
    let done = |arg0: u64, arg1: u32, aux0: u32, payload: Vec<u8>| VfsReply {
        op,
        status: STATUS_OK,
        arg0,
        arg1,
        aux0,
        aux1: 0,
        payload,
    };
    let reply = match req {
        Vfs2Request::Stat { .. } => stat_on_host(acc).map(|(is_dir, size)| {
            let (flags, mode) = if is_dir {
                (FLAG_IS_DIR, 0o040555)
            } else {
                (0, 0o100444)
            };
            done(size, flags, mode, Vec::new())
        }),
        Vfs2Request::ReadDir { cursor, .. } => match &acc.target {
            ScopedVfsTarget::Host(target) => check_direct_read(acc)
                .and_then(|()| list_host_target(target))
                .map(|entries| {
                    let (packed, next) = pack_readdir_page(&entries, cursor, max_pay);
                    done(0, next, 0, packed)
                }),
            _ => snap
                .ok_or(STATUS_EACCES)
                .and_then(|s| list_scoped(s, acc))
                .map(|entries| {
                    let (packed, next) = pack_readdir_page(&entries, cursor, max_pay);
                    done(0, next, 0, packed)
                }),
        },
        Vfs2Request::Read {
            offset, max_len, ..
        } => match &acc.target {
            ScopedVfsTarget::Host(target) => check_direct_read(acc)
                .and_then(|()| read_host_target(target, offset, (max_len as usize).min(max_pay)))
                .map(|bytes| done(bytes.len() as u64, 0, 0, bytes)),
            _ => Err(STATUS_EISDIR),
        },
        Vfs2Request::StatFs { .. } => {
            let synth = VfsStatFs {
                blocks: 1 << 20,
                bfree: 0,
                bavail: 0,
                files: 1 << 16,
                ffree: 0,
                bsize: 4096,
            };
            Ok(done(0, 0, 0, synth.to_le_bytes().to_vec()))
        }
        _ => Err(STATUS_EINVAL),
    };
    reply.unwrap_or_else(|status| VfsReply::error(op, status))
}
