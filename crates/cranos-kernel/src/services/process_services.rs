use core::sync::atomic::Ordering;

use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    AudioOutputErrKind, encode_ipc_reply_status, map_audio_output_err_code,
    validate_ipc_request_len,
};
use cranos_runtime::service_ipc::{SERVICE_IPC_HEADER_LEN, SERVICE_IPC_MAX_FRAME};
use cranos_runtime::{audio, files, service};

use crate::{hda, private_volume::PrivateFiles};

use super::broker::{
    HAS_IPC_ACTIVITY, KernelServiceBroker, SERVICE_BROKER, allocate_ipc_proc_id, revoke_process_ipc,
};

fn reply(result: Result<(), hda::OutputError>) -> service::Result<u64> {
    use hda::OutputError;
    match result {
        Ok(()) => Ok(service::OK),
        Err(OutputError::Invalid) => Err(map_audio_output_err_code(AudioOutputErrKind::Invalid)),
        Err(OutputError::Unavailable) => {
            Err(map_audio_output_err_code(AudioOutputErrKind::Unavailable))
        }
        Err(OutputError::Busy) => Err(map_audio_output_err_code(AudioOutputErrKind::Busy)),
        Err(OutputError::Timeout) => Err(map_audio_output_err_code(AudioOutputErrKind::Timeout)),
    }
}

pub struct Services {
    pub(crate) files: service::Result<PrivateFiles>,
    pub(crate) selected: Option<files::Selection>,
    audio: Option<hda::Output>,
    ipc_proc_id: u64,
}

impl Drop for Services {
    fn drop(&mut self) {
        let _ = revoke_process_ipc(self.ipc_proc_id);
    }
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
            ipc_proc_id: allocate_ipc_proc_id(),
        }
    }

    /// Dispatches one versioned `cranos-abi` service IPC frame inside `buf[..len]` and writes
    /// the serialized reply back into `buf`, returning `service::OK | reply_len` on success.
    pub fn ipc_request(&mut self, len: usize, buf: &mut [u8]) -> u64 {
        if !validate_ipc_request_len(
            len,
            buf.len(),
            SERVICE_IPC_HEADER_LEN,
            SERVICE_IPC_MAX_FRAME,
        ) {
            return service::INVALID;
        }
        let mut guard = SERVICE_BROKER.lock();
        HAS_IPC_ACTIVITY.store(true, Ordering::Release);
        let KernelServiceBroker {
            broker,
            provider,
            reply_scratch,
        } = &mut *guard;
        if broker
            .dispatch_frame_vec_into_with(self.ipc_proc_id, &buf[..len], provider, reply_scratch)
            .is_err()
        {
            return service::INVALID;
        }
        let status = match encode_ipc_reply_status(
            reply_scratch.len(),
            buf.len(),
            service::OK,
            service::FULL,
            service::LENGTH,
        ) {
            Ok(status) => status,
            Err(full) => return full,
        };
        buf[..reply_scratch.len()].copy_from_slice(reply_scratch);
        status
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
