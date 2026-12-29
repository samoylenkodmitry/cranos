use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    build_blob_namespace_dir, build_blob_path, filter_sort_valid_blob_keys,
};
use cranpose_services::blob_store::{BlobStore, BlobStoreError};

use crate::fat32;

const BLOB_ROOT: &str = "/esp/blobs";
const MAX_BLOB_BYTES: usize = 16 * 1024 * 1024;
const FLUSH_TIMEOUT_NS: u64 = 2_000_000_000;

pub(super) struct CranosBlobStore;

fn namespace_dir(namespace: &str) -> Result<String, BlobStoreError> {
    build_blob_namespace_dir(BLOB_ROOT, namespace)
        .ok_or_else(|| BlobStoreError::InvalidKey(String::from(namespace)))
}

fn blob_path(namespace: &str, key: &str) -> Result<String, BlobStoreError> {
    build_blob_path(BLOB_ROOT, namespace, key).map_err(|invalid_ns| {
        BlobStoreError::InvalidKey(String::from(if invalid_ns { namespace } else { key }))
    })
}

impl BlobStore for CranosBlobStore {
    fn read(&self, namespace: &str, key: &str) -> Result<Option<Vec<u8>>, BlobStoreError> {
        let path = blob_path(namespace, key)?;
        match fat32::read_complete(&path, MAX_BLOB_BYTES) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(fat32::NOT_FOUND) => Ok(None),
            Err(err) => Err(BlobStoreError::Io(String::from(err))),
        }
    }

    fn write(&self, namespace: &str, key: &str, data: &[u8]) -> Result<(), BlobStoreError> {
        let path = blob_path(namespace, key)?;
        if data.len() > MAX_BLOB_BYTES {
            return Err(BlobStoreError::Io(String::from(
                "blob exceeds 16 MiB limit",
            )));
        }
        fat32::write_blob_file(&path, data, MAX_BLOB_BYTES)
            .map_err(|err| BlobStoreError::Io(String::from(err)))
    }

    fn remove(&self, namespace: &str, key: &str) -> Result<(), BlobStoreError> {
        let path = blob_path(namespace, key)?;
        fat32::remove_file_sync(&path).map_err(|err| BlobStoreError::Io(String::from(err)))
    }

    fn list_keys(&self, namespace: &str) -> Result<Vec<String>, BlobStoreError> {
        let dir = namespace_dir(namespace)?;
        let entries = match fat32::list_dir(&dir) {
            Ok(entries) => entries,
            Err(fat32::NOT_FOUND) => return Ok(Vec::new()),
            Err(err) => return Err(BlobStoreError::Io(String::from(err))),
        };
        Ok(filter_sort_valid_blob_keys(entries))
    }

    fn flush(&self) -> Result<(), BlobStoreError> {
        if fat32::finish(FLUSH_TIMEOUT_NS) {
            Ok(())
        } else {
            Err(BlobStoreError::Io(String::from(
                "FAT32 write queue did not drain before timeout",
            )))
        }
    }
}
