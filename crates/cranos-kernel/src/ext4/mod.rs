//! Read-only GPT + ext4 (64-bit extents) filesystem driver over bare-metal NVMe.
//!
//! Powers SSD `.gguf` discovery, DMA extent collection, LLM file tools, and nested
//! Linux container image inspection via `cranos-fs`.

mod containers;
mod fs_ops;
mod models;
mod open_file;
mod volumes;

pub use cranos_fs::ext4::{
    DiscoveredContainerImage, DiscoveredModel, FsDirEntry, ModelSource, peek_gguf_metadata_bytes,
};

pub use containers::{
    container_folder, container_image_has_root_file, container_image_has_vfs_ro,
    discover_container_images, forget_images, inspect_installed_image, read_container_app_file,
    read_container_root_file,
};
pub use fs_ops::{
    grep_dir, is_settled, leaves, link_target, list_dir, locate, read_file_all, read_file_range,
    read_text_file, search_files,
};
pub use models::{
    ModelExtentMap, collect_model_extents, discover_models, discover_models_later,
    discovered_drafters,
};
pub use open_file::OpenFile;
pub use volumes::{
    add_volumes, has_volume, init, nvme_vol_indices, scan_additional_disks, volume_count,
};
