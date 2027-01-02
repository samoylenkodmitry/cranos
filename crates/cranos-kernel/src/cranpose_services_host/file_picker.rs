use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::kernel_ui_registry_launcher_hotpath::{
    CompactCaptureExt, classify_capture_sink,
};
use cranpose_services::{
    ContentError, ContentFolderRef, ContentFuture, ContentHandle, ContentSink, ContentSinkRef,
    FilePicker, FilePickerError, FilePickerOptions, PickerFuture, SaveDocumentRequest,
};

use crate::vr_captures::{self, Then};

struct CranosCaptureSink {
    prefix: &'static str,
    ext: CompactCaptureExt,
    mime: String,
    buf: RefCell<Vec<u8>>,
}

impl ContentSink for CranosCaptureSink {
    fn write_chunk(&self, bytes: Vec<u8>) -> ContentFuture<'_, Result<(), ContentError>> {
        let mut buf = self.buf.borrow_mut();
        if buf.is_empty() {
            *buf = bytes;
        } else {
            buf.extend_from_slice(&bytes);
        }
        Box::pin(async { Ok(()) })
    }

    fn finish(&self) -> ContentFuture<'_, Result<(), ContentError>> {
        let bytes = core::mem::take(&mut *self.buf.borrow_mut());
        let prefix = self.prefix;
        let ext = self.ext.clone();
        let spec = classify_capture_sink(&self.mime, ext.as_str(), prefix);
        let mime_static = spec.mime;
        let kind = spec.kind;
        let verb = spec.verb;
        let resolved_prefix = spec.prefix;
        let fallback_ext = spec.fallback_ext;
        let use_default_ext = ext.as_str().is_empty();
        Box::pin(async move {
            let final_ext = if use_default_ext {
                fallback_ext
            } else {
                ext.as_str()
            };
            vr_captures::save_capture(
                resolved_prefix,
                final_ext,
                mime_static,
                kind,
                bytes,
                Then::Toast(verb),
            )
            .map(|_| ())
            .map_err(ContentError::Io)
        })
    }
}

pub(super) struct CranosFilePicker;

impl FilePicker for CranosFilePicker {
    fn pick_file(
        &self,
        _options: FilePickerOptions,
    ) -> PickerFuture<Result<Option<ContentHandle>, FilePickerError>> {
        Box::pin(async { Err(FilePickerError::UnsupportedPlatform) })
    }

    fn pick_folder(
        &self,
        _options: FilePickerOptions,
    ) -> PickerFuture<Result<Option<ContentFolderRef>, FilePickerError>> {
        Box::pin(async { Err(FilePickerError::UnsupportedPlatform) })
    }

    fn save_document(
        &self,
        request: SaveDocumentRequest,
    ) -> PickerFuture<Result<Option<ContentSinkRef>, FilePickerError>> {
        let sink: ContentSinkRef = Rc::new(CranosCaptureSink {
            prefix: "cranshot",
            ext: CompactCaptureExt::from_filename(&request.file_name, "png"),
            mime: request.mime_type,
            buf: RefCell::new(Vec::new()),
        });
        Box::pin(async move { Ok(Some(sink)) })
    }
}
