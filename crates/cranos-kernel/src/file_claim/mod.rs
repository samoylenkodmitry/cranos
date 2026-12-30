//! Files on ext4 that CranOS reads or writes past their file system, as Linux writes a swap file.
//!
//! The snapshot store and the homes in image files need the speed of the disk. Each file has fixed
//! blocks and no hole. The storage service can have the volume mounted at the same time. It then tells
//! the blocks, and it refuses each request that reads, changes or moves a claimed file.
//!
//! CranOS only reads the image of a program. Others can read this file too, and it can have holes. See [`ReadClaim`].

mod opening;
mod protocol;
mod read;
mod write;

pub use opening::Opening;
pub use protocol::{LATER, NEEDS_SERVICE, TOO_OLD, UNSUITABLE, service_protects_files};
pub use read::ReadClaim;
pub use write::FileClaim;
