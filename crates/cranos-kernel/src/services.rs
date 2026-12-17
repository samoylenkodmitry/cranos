//! One service set per process. All entry points run after the return to
//! supervisor mappings. A request never contains an address or a run ID.
use crate::{hda, private_volume::PrivateFiles};
use cranos_runtime::{audio, files, service};

fn reply(result: Result<(), hda::OutputError>) -> service::Result<u64> {
    use hda::OutputError;
    match result {
        Ok(()) => Ok(service::OK),
        Err(OutputError::Invalid) => Err(service::INVALID),
        Err(OutputError::Unavailable) => Err(service::UNAVAILABLE),
        Err(OutputError::Busy) => Err(audio::BUSY),
        Err(OutputError::Timeout) => Err(service::IO),
    }
}

pub struct Services {
    pub(crate) files: service::Result<PrivateFiles>,
    pub(crate) selected: Option<files::Selection>,
    audio: Option<hda::Output>,
}

impl Services {
    pub fn open(
        file: &str,
        bytes: &[u8],
        data_policy: &[u8],
        audio_policy: &[u8],
        backup: &[u8],
    ) -> Self {
        let audio = core::str::from_utf8(audio_policy)
            .is_ok_and(|text| audio::permitted(text, file, bytes))
            .then(hda::Output::new);
        Self {
            files: PrivateFiles::open(file, bytes, data_policy, backup),
            selected: None,
            audio,
        }
    }
    pub fn file_request(
        &self,
        op: u64,
        len: usize,
        buf: &[u8],
    ) -> service::Result<crate::private_volume::Request> {
        if op == files::READ_SELECTED {
            if len != 0 {
                return Err(service::INVALID);
            }
            let read = self.selected.as_ref().ok_or(service::DENIED)?.request()?;
            return Ok(crate::private_volume::read_selected(read));
        }
        self.files
            .as_ref()
            .map(|files| files.request(op, len, buf))
            .map_err(|error| *error)
    }

    pub fn audio_request(&mut self, op: u64, len: usize, buf: &mut [u8]) -> u64 {
        let result = match op {
            audio::PLAY | audio::STREAM | audio::STOP => match &mut self.audio {
                None => Err(service::DENIED),
                Some(output) if op == audio::STREAM && len <= audio::mixer::CHUNK_FRAMES => {
                    audio::pcm(len, buf).and_then(|pcm| reply(output.stream(pcm)))
                }
                Some(output) if op == audio::PLAY => {
                    audio::pcm(len, buf).and_then(|pcm| reply(output.play(pcm)))
                }
                Some(output) if op == audio::STOP && len == 0 => reply(output.release()),
                _ => Err(service::INVALID),
            },
            _ => Err(service::INVALID),
        };
        result.unwrap_or_else(|error| error)
    }
}
