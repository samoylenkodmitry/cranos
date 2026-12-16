//! Verify one pinned source tree or extract it into a new host directory.
use cranos_runtime::{
    drive,
    source_store::{Index, Objects},
    toolchain::{Id, digest},
};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

struct Directory(PathBuf);

impl Objects for Directory {
    async fn read(&mut self, id: Id, limit: usize) -> Result<Vec<u8>, &'static str> {
        let name: String = id.iter().map(|b| format!("{b:02x}")).collect();
        let path = self.0.join(name);
        let meta = path.symlink_metadata().map_err(|_| "missing object")?;
        if !meta.is_file() || meta.len() > limit as u64 {
            return Err("invalid object type or size");
        }
        let mut data = Vec::with_capacity(meta.len() as usize);
        File::open(path)
            .map_err(|_| "open failed")?
            .take(limit as u64 + 1)
            .read_to_end(&mut data)
            .map_err(|_| "read failed")?;
        Ok(data)
    }
}

struct Staging {
    path: PathBuf,
    published: bool,
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn vacant(path: &Path) -> std::io::Result<()> {
    match path.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
        Ok(_) => Err(std::io::ErrorKind::AlreadyExists.into()),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(2..=3).contains(&args.len()) {
        return Err("expected STORE PIN [NEW_DIRECTORY]".into());
    }
    let mut dir = Directory(Path::new(&args[0]).join("objects"));
    let tree = drive(Index::open(&mut dir, digest(&args[1])?), || Ok(()))?;
    if tree.total_bytes() > 4usize << 30 {
        return Err("snapshot exceeds host extraction limit".into());
    }
    let dest = args.get(2).map(Path::new);
    let stage = if let Some(dest) = dest {
        vacant(dest)?;
        let tmp = dest.with_file_name(format!(".cranos-checkout-{}", std::process::id()));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&tmp)?;
        Some(Staging {
            path: tmp,
            published: false,
        })
    } else {
        None
    };
    for item in tree.files() {
        let data = drive(item.load(&mut dir, 128 << 20), || Ok(()))?;
        if let Some(stage) = &stage {
            let path = stage.path.join(item.path());
            fs::create_dir_all(path.parent().unwrap())?;
            let mut options = OpenOptions::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(if item.executable() { 0o755 } else { 0o644 });
            }
            options
                .write(true)
                .create_new(true)
                .open(path)?
                .write_all(&data)?;
        }
    }
    if let (Some(mut stage), Some(dest)) = (stage, dest) {
        vacant(dest)?;
        fs::rename(&stage.path, dest)?;
        stage.published = true;
    }
    println!(
        "Verified {} files ({} bytes)",
        tree.files().len(),
        tree.total_bytes()
    );
    Ok(())
}
