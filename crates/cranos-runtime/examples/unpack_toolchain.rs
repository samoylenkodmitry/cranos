//! Unpack one pinned build volume for host-side differential tests.
//! The output directory must be new.
use cranos_runtime::{
    drive,
    toolchain::{Catalog, Source, digest},
};
use std::{
    fs::{File, OpenOptions, create_dir, create_dir_all},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

struct Disk(File, usize);

impl Source for Disk {
    fn size(&self) -> usize {
        self.1
    }

    async fn read(&mut self, offset: usize, buf: &mut [u8]) -> Result<(), &'static str> {
        self.0
            .seek(SeekFrom::Start(offset as u64))
            .map_err(|_| "seek failed")?;
        self.0.read_exact(buf).map_err(|_| "short volume read")
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [image, id, revision, dest] = args.as_slice() else {
        return Err("expected IMAGE MANIFEST_SHA256 RUSTC_COMMIT NEW_OUTPUT_DIRECTORY".into());
    };
    let file = File::open(image)?;
    let bytes = usize::try_from(file.metadata()?.len())?;
    let mut disk = Disk(file, bytes);
    let catalog =
        drive(Catalog::open(&mut disk, digest(id)?), || Ok(()))?.ok_or("wrong build volume")?;
    if &catalog.commit != revision {
        return Err("incompatible rustc commit".into());
    }
    let root = Path::new(dest);
    create_dir(root)?;
    for entry in catalog.files {
        let path = root.join(&entry.path);
        let data = drive(entry.load(&mut disk, 512 * 1024 * 1024), || Ok(()))?;
        create_dir_all(path.parent().unwrap())?;
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?
            .write_all(&data)?;
    }
    Ok(())
}
