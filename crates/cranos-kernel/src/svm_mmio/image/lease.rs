use alloc::string::String;

use crate::sync::SpinMutex;
use cranos_runtime::image_lease::ImageLeases;

static IMAGES: SpinMutex<ImageLeases> = SpinMutex::new(ImageLeases::new());

// The path of an image that a guest reads. No install replaces the file while this value lives.
pub(super) struct OpenImage(String);

impl OpenImage {
    pub(super) fn new(svc_path: String) -> Result<Self, String> {
        IMAGES.lock().open(&svc_path)?;
        Ok(Self(svc_path))
    }
}

impl Drop for OpenImage {
    fn drop(&mut self) {
        IMAGES.lock().close(&self.0);
    }
}

/// The right of one install to replace an image. No guest opens the image while this value lives.
pub struct ImageReplacement(u64);

impl ImageReplacement {
    pub fn new(svc_path: &str) -> Result<Self, String> {
        let id = getrandom::u64().map_err(|_| "no random number for the install")?;
        IMAGES.lock().replace(svc_path, id)?;
        Ok(Self(id))
    }

    pub fn id(&self) -> u64 {
        self.0
    }
}

impl Drop for ImageReplacement {
    fn drop(&mut self) {
        IMAGES.lock().end_replace(self.0);
    }
}
