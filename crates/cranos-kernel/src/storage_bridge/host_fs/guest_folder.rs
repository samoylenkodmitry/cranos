use super::super::{
    MAX_VFS_BULK_PAYLOAD_BYTES, OP_FSYNC, OP_READ, OP_READDIR, OP_RENAME, OP_RMDIR, OP_STAT,
    OP_UNLINK, String, Vec, VfsMessage, build_guest_folder_child_payload_into,
    build_guest_folder_rename_payload_into, execute_vfs2_rpc_async, iter_readdir_page,
    validate_readdir_page, write_guest_folder_child_rel_into, write_storage_publish_fsync_err_into,
    write_storage_text_parts_into,
};
use super::lifecycle::checked;

/// A folder that a guest filled. A name in it can be a link, so no request here follows one.
pub struct GuestFolder {
    vol: String,
    path: String,
}

impl GuestFolder {
    /// `path` is a service path, like `/vol0/cranos/images/job-1`.
    pub fn new(vol: &str, path: String) -> Self {
        Self {
            vol: String::from(vol),
            path,
        }
    }

    async fn call(&self, op: u16, below: &str, arg0: u64, arg1: u32) -> Result<VfsMessage, String> {
        let writes = !matches!(op, OP_STAT | OP_READDIR | OP_READ);
        let mut path = Vec::with_capacity(self.path.len() + below.len());
        path.extend_from_slice(self.path.as_bytes());
        path.extend_from_slice(below.as_bytes());
        let base = self.path.len() as u32;
        checked(
            op,
            execute_vfs2_rpc_async(&self.vol, writes, op, arg0, arg1, 0, base, path).await,
        )
    }

    async fn call_child(
        &self,
        op: u16,
        child_name: &str,
        arg0: u64,
        arg1: u32,
    ) -> Result<VfsMessage, String> {
        let writes = !matches!(op, OP_STAT | OP_READDIR | OP_READ);
        let mut path = Vec::new();
        build_guest_folder_child_payload_into(&self.path, child_name, &mut path);
        let base = self.path.len() as u32;
        checked(
            op,
            execute_vfs2_rpc_async(&self.vol, writes, op, arg0, arg1, 0, base, path).await,
        )
    }

    /// Reads a text file of at most `max` bytes.
    pub async fn read_text(&self, name: &str, max: u32) -> Result<String, String> {
        let bytes = self.call_child(OP_READ, name, 0, max + 1).await?.payload;
        if bytes.len() > max as usize {
            let mut msg = String::new();
            write_storage_text_parts_into("", name, " is too long", &mut msg);
            return Err(msg);
        }
        String::from_utf8(bytes).map_err(|_| {
            let mut msg = String::new();
            write_storage_text_parts_into("", name, " is not a text", &mut msg);
            msg
        })
    }

    /// Moves the regular file `name` to the service path `dst` on the same volume. The data is on the
    /// disk before the move, so a power loss leaves the old or the new file at `dst`.
    pub async fn publish(&self, name: &str, dst: &str) -> Result<(), String> {
        const TYPE: u32 = 0o170000;
        const REGULAR: u32 = 0o100000;
        if self.call_child(OP_STAT, name, 0, 0).await?.aux0 & TYPE != REGULAR {
            let mut msg = String::new();
            write_storage_text_parts_into("", name, " is not a file", &mut msg);
            return Err(msg);
        }
        self.call_child(OP_FSYNC, name, 0, 0).await?;
        let mut paths = Vec::new();
        let src_len = build_guest_folder_rename_payload_into(&self.path, name, dst, &mut paths);
        // The base of the first path is in the low half. The host chose the second path.
        let (len, base) = (src_len as u32, self.path.len() as u32);
        checked(
            OP_RENAME,
            execute_vfs2_rpc_async(&self.vol, true, OP_RENAME, 0, 0, len, base, paths).await,
        )?;
        let parent = dst.rsplit_once('/').map_or("", |(parent, _)| parent);
        // The move changes both folders in one step of the ext4 journal.
        let synced = execute_vfs2_rpc_async(
            &self.vol,
            true,
            OP_FSYNC,
            0,
            0,
            0,
            0,
            parent.as_bytes().to_vec(),
        );
        checked(OP_FSYNC, synced.await)
            .map(|_| ())
            .map_err(|error| {
                let mut msg = String::new();
                write_storage_publish_fsync_err_into(name, &error, &mut msg);
                msg
            })
    }

    /// Removes the folder and at most `budget` entries in it.
    pub async fn remove(&self, budget: usize) -> Result<(), String> {
        let mut left = budget;
        let mut open = alloc::vec![String::new()];
        let mut child_path = String::with_capacity(64);
        while !open.is_empty() {
            let list = {
                let folder = open[open.len() - 1].as_str();
                self.call(OP_READDIR, folder, 0, MAX_VFS_BULK_PAYLOAD_BYTES as u32)
                    .await?
            };
            if !validate_readdir_page(&list.payload) {
                return Err(String::from("the storage service sent a broken list"));
            }
            let mut last_dir: Option<&str> = None;
            let prefix_len = {
                let folder = open[open.len() - 1].as_str();
                child_path.clear();
                child_path.push_str(folder);
                child_path.push('/');
                child_path.len()
            };
            for entry in iter_readdir_page(&list.payload) {
                if entry.is_dir {
                    last_dir = Some(entry.name);
                    continue;
                }
                child_path.truncate(prefix_len);
                child_path.push_str(entry.name);
                left = left.checked_sub(1).ok_or("the folder has too many files")?;
                self.call(OP_UNLINK, &child_path, 0, 0).await?;
            }
            if let Some(dir_name) = last_dir {
                left = left.checked_sub(1).ok_or("the folder has too many files")?;
                let mut next = String::new();
                write_guest_folder_child_rel_into(
                    open[open.len() - 1].as_str(),
                    dir_name,
                    &mut next,
                );
                open.push(next);
            } else if list.arg1 == 0 {
                let folder = open[open.len() - 1].as_str();
                self.call(OP_RMDIR, folder, 0, 0).await?;
                open.pop();
            }
        }
        Ok(())
    }
}
