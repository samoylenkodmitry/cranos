use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::fb_kvm_stream_hotpath::claim_path_volume;
use cranos_runtime::storage_rpc::{RpcTicket, StorageRpcBroker};
use cranos_runtime::storage_service::ReadFile;
use cranos_runtime::vfs_bridge::{OP_CLAIM_FILE, STATUS_OK};

use crate::storage_bridge::{self, LEASES};

use super::protocol::{READS, WRITES, message};

/// The volumes of a service that just started. They stay closed for requests until the service knows
/// each open claim and its blocks. Without a good answer nobody writes to the volume of the claim.
pub struct Opening {
    generation: u64,
    volumes: Vec<(String, bool)>,
    claims: Vec<(RpcTicket, String)>,
    reads: Vec<(RpcTicket, ReadFile)>,
    // The time limit for a release after the last claim.
    limit_ns: u64,
}

impl Opening {
    /// Sends the open claims. The caller holds the queue, so a release cannot overtake its claim.
    pub fn new(
        broker: &mut StorageRpcBroker,
        generation: u64,
        protects_files: bool,
        volumes: Vec<(String, bool)>,
        now_ns: u64,
    ) -> Self {
        if protects_files {
            LEASES.lock().add_protector(generation);
        } else {
            crate::kprintln!(
                "[storage] STORAGE.CPO is too old. A disk with a home in a file is read-only for programs."
            );
        }
        let mut files = LEASES.lock().files_of_service(generation);
        // The service changes nothing on a volume for reading, so a claim there has no use.
        let needs_claim = |path: &str| {
            volumes
                .iter()
                .any(|(vol, rw)| *rw && claim_path_volume(path) == Some(vol.as_str()))
        };
        files.retain(|(path, ..)| needs_claim(path));
        let mut reads = LEASES.lock().read_files_of_service(generation);
        reads.retain(|file| needs_claim(&file.path));
        let mut opening = Self {
            generation,
            volumes,
            claims: Vec::with_capacity(files.len()),
            reads: Vec::with_capacity(reads.len()),
            limit_ns: 0,
        };
        // Each request waits for the ones before it.
        let mut deadline = now_ns;
        for file in reads {
            if !protects_files {
                leave_places(&file);
                continue;
            }
            deadline = deadline.saturating_add(storage_bridge::VFS2_RPC_TIMEOUT_NS);
            let question = message(&file.path, file.bytes, READS.take, &[]);
            match broker.enqueue(generation, OP_CLAIM_FILE, question, deadline) {
                Ok(ticket) => opening.reads.push((ticket, file)),
                Err(_) => leave_places(&file),
            }
        }
        for (path, bytes, parts) in files {
            deadline = deadline.saturating_add(storage_bridge::VFS2_RPC_TIMEOUT_NS);
            if !protects_files {
                opening.close(&path);
                continue;
            }
            match broker.enqueue(
                generation,
                OP_CLAIM_FILE,
                message(&path, bytes, WRITES.take, &parts),
                deadline,
            ) {
                Ok(ticket) => opening.claims.push((ticket, path)),
                Err(_) => opening.fault(&path),
            }
        }
        opening.limit_ns = deadline.saturating_add(storage_bridge::VFS2_RPC_TIMEOUT_NS);
        opening
    }

    fn close(&mut self, path: &str) {
        let vol = claim_path_volume(path);
        for (_, writable) in self
            .volumes
            .iter_mut()
            .filter(|(name, _)| Some(name.as_str()) == vol)
        {
            *writable = false;
        }
    }

    fn fault(&mut self, path: &str) {
        crate::kprintln!(
            "[storage] fault: the storage service does not protect {path}. Its disk is read-only now."
        );
        self.close(path);
    }

    /// Returns true after the last answer.
    pub fn poll(&mut self, broker: &mut StorageRpcBroker) -> bool {
        let mut i = 0usize;
        while i < self.claims.len() {
            let ticket = self.claims[i].0;
            match broker.take_completed(ticket) {
                None => i += 1,
                Some(Ok(reply)) if reply.status == STATUS_OK => {
                    self.claims.swap_remove(i);
                }
                Some(_) => {
                    let (_, path) = self.claims.swap_remove(i);
                    self.fault(&path);
                }
            }
        }
        self.reads.retain(|(ticket, file)| {
            let Some(reply) = broker.take_completed(*ticket) else {
                return true;
            };
            if !reply.is_ok_and(|it| it.status == STATUS_OK && it.payload == file.parts) {
                leave_places(file);
                let release = message(&file.path, 0, READS.leave, &[]);
                let (generation, limit) = (self.generation, self.limit_ns);
                if let Ok(ticket) = broker.enqueue(generation, OP_CLAIM_FILE, release, limit) {
                    broker.leave(ticket);
                }
            }
            false
        });
        self.claims.is_empty() && self.reads.is_empty()
    }

    /// Opens the volumes for requests.
    pub fn finish(self) {
        let mut leases = LEASES.lock();
        for (vol, writable) in &self.volumes {
            leases.confirm_mounted(self.generation, vol, *writable);
        }
    }

    /// The service ended first.
    pub fn cancel(self, broker: &mut StorageRpcBroker) {
        let reads = self.reads.into_iter().map(|(ticket, _)| ticket);
        for ticket in self
            .claims
            .into_iter()
            .map(|(ticket, _)| ticket)
            .chain(reads)
        {
            broker.cancel(ticket);
        }
    }
}

// The programs of this file go on with requests to the service.
fn leave_places(file: &ReadFile) {
    LEASES.lock().release_file(file.id);
    crate::kprintln!(
        "[storage] the storage service does not protect {}. It reads this file for the programs now.",
        file.path
    );
}
