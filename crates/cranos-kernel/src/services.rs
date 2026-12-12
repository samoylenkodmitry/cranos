//! One service set per process. All entry points run after the return to
//! supervisor mappings. A request never contains an address or a run ID.
use crate::{fat32, hda, private_volume::PrivateFiles};
use cranos_runtime::{audio, service};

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
    files: service::Result<PrivateFiles>,
    audio: Option<hda::Output>,
}

impl Services {
    pub fn open(file: &str, bytes: &[u8]) -> Self {
        let audio = fat32::read_file("/esp/EFI/cranos/AUDIO.CFG", 4097)
            .ok()
            .filter(|policy| {
                core::str::from_utf8(policy).is_ok_and(|text| audio::permitted(text, file, bytes))
            })
            .map(|_| hda::Output::new());
        Self {
            files: PrivateFiles::open(file, bytes),
            audio,
        }
    }
    pub fn file_request(
        &self,
        op: u64,
        len: usize,
        buf: &[u8],
    ) -> service::Result<crate::private_volume::Request> {
        self.files
            .as_ref()
            .map(|files| files.request(op, len, buf))
            .map_err(|error| *error)
    }

    pub fn audio_request(&mut self, op: u64, len: usize, buf: &mut [u8]) -> u64 {
        let result = match op {
            audio::PLAY | audio::STOP => match &mut self.audio {
                None => Err(service::DENIED),
                Some(output) if op == audio::PLAY => {
                    audio::pcm(len, buf).and_then(|pcm| reply(output.play(pcm)))
                }
                Some(output) if len == 0 => reply(output.release()),
                _ => Err(service::INVALID),
            },
            _ => Err(service::INVALID),
        };
        result.unwrap_or_else(|error| error)
    }
}
