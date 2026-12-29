use super::state::esp;
use crate::fat32;
use alloc::sync::Arc;
use alloc::{string::String, vec::Vec};
use core::task::Poll;
use cranos_boot_info::slots::*;
use cranos_runtime::kernel_boot_s3_search_hotpath::{
    write_boot_slot_write_note_into, write_esp_cranos_path_into,
};
use sha2::{Digest, Sha256};

const HASH_CHUNK: usize = 512 * 1024;
pub(super) const MAX_SLOT_META_WRITE_BYTES: usize = 512 * 1024;

pub(super) fn path(name: &str) -> Result<String, &'static str> {
    let index = esp().ok_or("boot ESP unavailable or ambiguous")?;
    let mut out = String::with_capacity(20 + name.len());
    write_esp_cranos_path_into(&mut out, index, name);
    Ok(out)
}

async fn yield_once() {
    let mut yielded = false;
    core::future::poll_fn(|_| {
        if yielded {
            Poll::Ready(())
        } else {
            yielded = true;
            Poll::Pending
        }
    })
    .await;
}

pub(super) async fn describe_later(bytes: &[u8]) -> Result<Image, String> {
    if !(MIN_IMAGE..=MAX_IMAGE).contains(&bytes.len())
        || !bytes.starts_with(b"\x7fELF\x02\x01")
        || bytes[18..20] != 62u16.to_le_bytes()
    {
        return Err(String::from(
            "expected a 256 KiB to 128 MiB x86-64 kernel ELF",
        ));
    }
    let mut hasher = Sha256::new();
    for (idx, chunk) in bytes.chunks(HASH_CHUNK).enumerate() {
        if idx > 0 {
            yield_once().await;
        }
        hasher.update(chunk);
    }
    Ok(Image {
        size: bytes.len(),
        hash: hasher.finalize().into(),
    })
}

pub(super) async fn read_image_later(name: &str) -> Result<(Vec<u8>, Image), String> {
    let data = fat32::read_complete_later(&path(name)?, MAX_IMAGE).await?;
    let image = describe_later(&data).await?;
    Ok((data, image))
}

pub(super) async fn metadata_later(name: &str) -> Result<Option<Vec<u8>>, String> {
    match fat32::read_complete_later(&path(name)?, MAX_META).await {
        Ok(bytes) => Ok(Some(bytes)),
        Err(fat32::NOT_FOUND) => Ok(None),
        Err(e) => Err(String::from(e)),
    }
}

pub(super) async fn banks_later() -> Result<[Option<Stable>; 2], String> {
    let b0 = metadata_later(BANKS[0].0)
        .await?
        .as_deref()
        .and_then(Stable::decode);
    let b1 = metadata_later(BANKS[1].0)
        .await?
        .as_deref()
        .and_then(Stable::decode);
    Ok([b0, b1])
}

pub(super) async fn replace_file_later(
    name: &str,
    data: Vec<u8>,
    limit: usize,
) -> Result<String, String> {
    let full = path(name)?;
    let len = data.len();
    let number = fat32::replace_verified_later(&full, Arc::new(data), limit)?;
    fat32::wait_result(number).await?;
    let mut note = String::with_capacity(64 + name.len());
    write_boot_slot_write_note_into(&mut note, len, name);
    Ok(note)
}
