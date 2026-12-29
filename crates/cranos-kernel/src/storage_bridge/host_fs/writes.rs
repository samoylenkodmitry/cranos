use super::super::{
    MAX_VFS_BULK_PAYLOAD_BYTES, OP_CREATE, OP_REPLACE, OP_UNLINK, OP_WRITE, REPLACE_LATER, String,
    Vec, document, execute_vfs2_rpc_async, split_normalized_service_path,
    write_host_vfs_written_json_into, write_storage_short_write_err_into,
    write_storage_text_limit_err_into,
};
use super::lifecycle::{checked, parse_live_service_target_into};

/// Writes a small file of CranOS in place. No draft stays beside it when the caller stops early. The file can then be
/// empty or hold a part of the text, so its reader must check it. `file` is a path in the storage service.
pub async fn write_in_place(vol: &str, file: &str, text: &str) -> Result<(), String> {
    let made = execute_vfs2_rpc_async(
        vol,
        true,
        OP_CREATE,
        0,
        0o644,
        document::O_TRUNC,
        0,
        file.as_bytes().to_vec(),
    )
    .await;
    checked(OP_CREATE, made)?;
    let mut payload = Vec::with_capacity(file.len().saturating_add(text.len()));
    payload.extend_from_slice(file.as_bytes());
    payload.extend_from_slice(text.as_bytes());
    let written =
        execute_vfs2_rpc_async(vol, true, OP_WRITE, 0, 0, file.len() as u32, 0, payload).await;
    if checked(OP_WRITE, written)?.arg0 != text.len() as u64 {
        return Err(String::from("the volume is full"));
    }
    Ok(())
}

/// Writes a whole text file. After a failure or a loss of power the path has its old or its new text. A new path has
/// its whole text, or it does not exist. On ext4 a loss of power soon after the answer can bring the old state back.
pub async fn write_text(path: String, text: String) -> Result<String, String> {
    let mut file = String::with_capacity(path.len().saturating_add(4));
    let (vol_len, _) = parse_live_service_target_into(&path, &mut file)
        .ok_or("path is not on a partition mounted by storage-service")?;
    let (vol, _) = split_normalized_service_path(&file, vol_len)
        .ok_or("path is not on a partition mounted by storage-service")?;
    let (base, draft) =
        document::beside(&file, crate::cpu::now_nanos()).ok_or("the path has no file name")?;
    let most = MAX_VFS_BULK_PAYLOAD_BYTES.saturating_sub(draft.len());
    if text.len() > most {
        let mut msg = String::new();
        write_storage_text_limit_err_into(text.len(), most, &mut msg);
        return Err(msg);
    }
    let (base, len) = (base as u32, draft.len() as u32);
    let ask = async |op, arg1, aux0, aux1, payload: Vec<u8>| {
        checked(
            op,
            execute_vfs2_rpc_async(vol, true, op, 0, arg1, aux0, aux1, payload).await,
        )
    };
    ask(
        OP_CREATE,
        0o644,
        document::O_EXCL,
        base,
        draft.as_bytes().to_vec(),
    )
    .await?;
    let saved = async {
        let mut write_pay = Vec::with_capacity(draft.len() + text.len());
        write_pay.extend_from_slice(draft.as_bytes());
        write_pay.extend_from_slice(text.as_bytes());
        let written = ask(OP_WRITE, 0, len, base, write_pay).await?.arg0;
        if written != text.len() as u64 {
            let mut msg = String::new();
            write_storage_short_write_err_into(written, text.len(), &mut msg);
            return Err(msg);
        }
        let mut replace_pay = Vec::with_capacity(draft.len() + file.len());
        replace_pay.extend_from_slice(draft.as_bytes());
        replace_pay.extend_from_slice(file.as_bytes());
        ask(
            OP_REPLACE,
            REPLACE_LATER,
            len,
            base | base << 16,
            replace_pay,
        )
        .await
    };
    if let Err(why) = saved.await {
        let _ = ask(OP_UNLINK, 0, 0, base, draft.into_bytes()).await;
        return Err(why);
    }
    let mut out = String::new();
    write_host_vfs_written_json_into(vol, text.len(), &mut out);
    Ok(out)
}
