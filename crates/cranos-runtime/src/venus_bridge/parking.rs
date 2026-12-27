//! The card of a closed program waits in the graphics service for the next start of this program.
//!
//! The saved memory of a guest holds the numbers of its contexts and resources. The objects behind
//! these numbers live only in the worker of the client. So the worker stays, and the woken guest gets
//! the same one. The old guest loses all pages of the worker first. The woken guest gets the pages at
//! the same guest addresses before it runs.
//!
//! A worker exists one time. A woken guest changes it, so the token of a saved memory works one time.

use super::{
    CTRL_HDR_BYTES, CancelProbe, ClientState, CtrlHdr, GuestNptAction, NO_DESCRIPTOR, PendingKind,
    PendingServiceOp, VenusBridge,
};
use crate::gpu_service::ClientGrant;
use alloc::string::String;
use alloc::vec::Vec;

/// Names the one saved memory that can use a parked card. CranOS takes it from its own record of the
/// copy. A guest never sends it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardToken {
    /// The program to which the saved memory belongs.
    pub program: String,
    /// The moment of the copy on the clock of the guest. A newer copy has another one.
    pub copy: u64,
}

type Mapping = (u32, u64);

#[derive(Clone, Debug)]
pub(super) enum Place {
    Guest,
    Parked {
        token: CardToken,
        since_ns: u64,
        mappings: Vec<Mapping>,
    },
    Attaching {
        mappings: Vec<Mapping>,
    },
}

impl Place {
    pub(super) const fn is_parked(&self) -> bool {
        matches!(self, Self::Parked { .. })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParkedCard {
    pub program: String,
    pub since_ns: u64,
    /// The memory of the blobs. The worker can hold more.
    pub blob_bytes: u64,
    /// The worker has ended, so the program cannot continue.
    pub dead: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attach {
    Waiting,
    /// The actions for all pages wait for the guest. See [`VenusBridge::pop_guest_completion`].
    Ready,
    Failed,
}

impl VenusBridge {
    /// Returns true when nothing is on its way between the guest and its worker. Only then the
    /// memory of the guest and the worker fit together.
    pub fn is_quiet(&self, grant: ClientGrant) -> bool {
        let Some(client) = self.client(grant) else {
            return false;
        };
        client.opened
            && !client.dead
            && matches!(client.place, Place::Guest)
            && client.pending_count == 0
            && client.queued_cmds.is_empty()
            && client.ready.is_empty()
            && client.cancel_probe == CancelProbe::Off
            && !self.client_has_inflight_op(grant)
            && !self.waiting_fences.iter().any(|fence| fence.grant == grant)
            && !self.pending_unmaps.iter().any(|unmap| unmap.grant == grant)
    }

    /// Keeps the worker of a guest that has ended. The caller takes the pages of the returned actions
    /// from the old guest and confirms each one, like after [`VenusBridge::close_client`].
    pub fn park(
        &mut self,
        grant: ClientGrant,
        token: CardToken,
        now_ns: u64,
    ) -> Result<Vec<GuestNptAction>, String> {
        if !self.is_quiet(grant) {
            return Err(String::from("the graphics card still works for this guest"));
        }
        if self.clients.iter().any(
            |c| matches!(&c.place, Place::Parked { token: t, .. } if t.program == token.program),
        ) {
            return Err(String::from("this program has a parked card already"));
        }
        let client_idx = self.clients.iter().position(|c| c.grant == grant);
        let client_idx = client_idx.ok_or_else(|| String::from("unknown GPU client grant"))?;
        let res_len = self.clients[client_idx].resources.len();
        let mut mapped_count = 0usize;
        for r in &self.clients[client_idx].resources {
            if r.mapped.is_some() {
                mapped_count += 1;
            }
        }
        let mut mappings = Vec::with_capacity(mapped_count);
        let mut actions = Vec::with_capacity(mapped_count);
        self.clients[client_idx].place = Place::Parked {
            token,
            since_ns: now_ns,
            mappings: Vec::new(),
        };
        for ridx in 0..res_len {
            let (id, mapped, size) = {
                let r = &mut self.clients[client_idx].resources[ridx];
                (r.resource_id, r.mapped.take(), r.size)
            };
            if let Some(old) = mapped {
                mappings.push((id, old.guest_offset));
                actions.push(self.begin_blob_unmap(grant, id, old, size, false));
            }
        }
        if let Place::Parked { mappings: dst, .. } = &mut self.clients[client_idx].place {
            *dst = mappings;
        }
        Ok(actions)
    }

    /// Gives the parked card to the guest that starts from the saved memory with this token. The token
    /// does not work again after that. See [`VenusBridge::attach_state`] for the next step.
    pub fn attach(&mut self, token: &CardToken) -> Result<ClientGrant, String> {
        let own =
            |c: &ClientState| matches!(&c.place, Place::Parked { token: own, .. } if own == token);
        let client_idx = self.clients.iter().position(own);
        let client_idx = client_idx.ok_or_else(|| String::from("no parked card has this token"))?;
        let client = &mut self.clients[client_idx];
        let grant = client.grant;
        if client.dead {
            return Err(String::from("the worker of this program has ended"));
        }
        if self.pending_unmaps.iter().any(|unmap| unmap.grant == grant) {
            return Err(String::from("the old guest still has pages of this card"));
        }
        let Place::Parked { mappings, .. } = core::mem::replace(&mut client.place, Place::Guest)
        else {
            return Err(String::from("no parked card has this token"));
        };
        client.place = Place::Attaching { mappings };
        // A mapping without a request stays missing. The caller sees it in the state and can end
        // the client with this grant.
        let _ = self.request_mappings(client_idx);
        Ok(grant)
    }

    /// Asks one more time for the pages that the service did not give.
    pub fn attach_again(&mut self, grant: ClientGrant) -> Result<(), String> {
        let client_idx = self.clients.iter().position(|c| c.grant == grant);
        let client_idx = client_idx.ok_or_else(|| String::from("unknown GPU client grant"))?;
        self.request_mappings(client_idx)
    }

    fn request_mappings(&mut self, client_idx: usize) -> Result<(), String> {
        let hdr = CtrlHdr {
            cmd_type: 0,
            flags: 0,
            fence_id: 0,
            ctx_id: 0,
            ring_idx: 0,
        };
        let len = match &self.clients[client_idx].place {
            Place::Attaching { mappings } => mappings.len(),
            _ => 0,
        };
        for idx in 0..len {
            let next = {
                let c = &self.clients[client_idx];
                let Place::Attaching { mappings } = &c.place else {
                    break;
                };
                c.missing_mapping_at(mappings[idx])
            };
            if let Some((resource_id, guest_offset, size)) = next {
                self.request_map(
                    client_idx,
                    NO_DESCRIPTOR,
                    hdr,
                    CTRL_HDR_BYTES,
                    resource_id,
                    guest_offset,
                    size,
                )?;
            }
        }
        Ok(())
    }

    /// The guest starts after [`Attach::Ready`] and after it has the pages of all waiting actions.
    pub fn attach_state(&self, grant: ClientGrant) -> Attach {
        let Some(client) = self.client(grant).filter(|client| !client.dead) else {
            return Attach::Failed;
        };
        let asks = |op: &PendingServiceOp| {
            op.grant == grant && matches!(op.kind, PendingKind::MapBlob { .. })
        };
        if self.inflight_ops.iter().any(asks) {
            Attach::Waiting
        } else if !client.has_missing_mappings() {
            Attach::Ready
        } else {
            Attach::Failed
        }
    }

    /// The guest runs with its card again.
    pub fn attached(&mut self, grant: ClientGrant) {
        if let Some(client) = self.clients.iter_mut().find(|c| c.grant == grant) {
            client.place = Place::Guest;
        }
    }

    /// Ends the worker of a program that does not continue any more. Its token dies with it. Returns the
    /// grant of the worker.
    pub fn end_parked(&mut self, program: &str) -> Option<ClientGrant> {
        let own = |c: &&ClientState| matches!(&c.place, Place::Parked { token, .. } if token.program == program);
        let grant = self.clients.iter().find(own)?.grant;
        // The old guest confirms its own pages. A parked client has no others.
        self.close_client(grant).ok()?;
        Some(grant)
    }

    /// Returns true when a living worker waits for this token.
    pub fn holds(&self, token: &CardToken) -> bool {
        let own =
            |c: &ClientState| matches!(&c.place, Place::Parked { token: own, .. } if own == token);
        self.clients
            .iter()
            .any(|client| own(client) && !client.dead)
    }

    pub fn parked_count(&self) -> usize {
        self.clients
            .iter()
            .filter(|client| client.place.is_parked())
            .count()
    }

    /// Populates `out` with programs holding a parked card (oldest first), reusing `out`.
    pub fn parked_into(&self, out: &mut Vec<ParkedCard>) {
        out.clear();
        for client in &self.clients {
            if let Place::Parked {
                token, since_ns, ..
            } = &client.place
            {
                out.push(ParkedCard {
                    program: token.program.clone(),
                    since_ns: *since_ns,
                    blob_bytes: client.used_bytes,
                    dead: client.dead,
                });
            }
        }
        out.sort_by_key(|card| card.since_ns);
    }

    /// The programs with a parked card. The one that waits for the longest time comes first.
    pub fn parked(&self) -> Vec<ParkedCard> {
        let mut cards = Vec::with_capacity(self.parked_count());
        self.parked_into(&mut cards);
        cards
    }

    fn client(&self, grant: ClientGrant) -> Option<&ClientState> {
        self.clients.iter().find(|client| client.grant == grant)
    }
}

impl ClientState {
    fn missing_mapping_at(&self, (id, offset): Mapping) -> Option<(u32, u64, u64)> {
        let resource = self.resources.iter().find(|r| r.resource_id == id);
        match resource {
            Some(r) if r.mapped.as_ref().is_some_and(|m| m.guest_offset == offset) => None,
            Some(r) => Some((id, offset, r.size)),
            // The service answers this with an error, so the attach fails.
            None => Some((id, offset, 0)),
        }
    }

    fn has_missing_mappings(&self) -> bool {
        let Place::Attaching { mappings } = &self.place else {
            return false;
        };
        mappings
            .iter()
            .any(|&m| self.missing_mapping_at(m).is_some())
    }
}
