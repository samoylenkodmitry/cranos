use super::super::pack::Memory;
use super::queue::{Copy, System};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::write_prefixed_err_into;
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::{
    open_packed_snapshot_span, open_packed_snapshot_span_blocks, open_packed_snapshot_span_uniform,
    sealed_snapshot_span_blocks, sealed_snapshot_span_lens, sealed_snapshot_span_uniform,
};
use cranos_runtime::linux_base;
use cranos_runtime::sealed::{self, Block};
use cranos_runtime::store_keys::Kind;
use cranos_runtime::vm_snapshot::{
    SnapshotManifest, SnapshotStoreSlot, encode_manifest, encode_packed_header,
};

pub(super) fn prefixed_err(prefix: &str, err: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + err.len());
    write_prefixed_err_into(&mut out, prefix, err);
    out
}

pub(super) fn failed(error: &'static str) -> String {
    prefixed_err("write CRANDSK3: ", error)
}

pub(super) enum About {
    Program(Box<SnapshotManifest>),
    System(Vec<u8>),
}

pub(super) enum Head {
    Open(Box<SnapshotManifest>),
    Sealed(sealed::Save, Vec<u8>),
}

impl Head {
    pub(super) async fn new(key: &str, about: About) -> Result<Self, &'static str> {
        Ok(match about {
            About::System(about) => Self::Sealed(
                crate::store_key::new_save(Kind::Systems)
                    .await?
                    .ok_or("it has no key")?,
                about,
            ),
            About::Program(manifest) if key == linux_base::KEY => Self::Open(manifest),
            About::Program(manifest) => match crate::store_key::new_save(Kind::Programs).await? {
                Some(save) => Self::Sealed(save, encode_manifest(&manifest)?),
                None => Self::Open(manifest),
            },
        })
    }

    pub(super) fn span_uniform(
        &self,
        count: usize,
        uniform_len: u32,
    ) -> Result<(u64, u64), String> {
        match self {
            Self::Open(manifest) => open_packed_snapshot_span_uniform(manifest, count, uniform_len)
                .map_err(|e| prefixed_err("encode CRANDSK3 header: ", e)),
            Self::Sealed(_, about) => {
                sealed_snapshot_span_uniform(about.len(), count, uniform_len).map_err(String::from)
            }
        }
    }

    pub(super) fn span_lens(&self, stored: &[u32]) -> Result<(u64, u64), String> {
        match self {
            Self::Open(manifest) => open_packed_snapshot_span(manifest, stored)
                .map_err(|e| prefixed_err("encode CRANDSK3 header: ", e)),
            Self::Sealed(_, about) => {
                sealed_snapshot_span_lens(about.len(), stored).map_err(String::from)
            }
        }
    }

    pub(super) fn span_blocks(&self, blocks: &[Block]) -> Result<(u64, u64), String> {
        match self {
            Self::Open(manifest) => open_packed_snapshot_span_blocks(manifest, blocks)
                .map_err(|e| prefixed_err("encode CRANDSK3 header: ", e)),
            Self::Sealed(_, about) => {
                sealed_snapshot_span_blocks(about.len(), blocks).map_err(String::from)
            }
        }
    }

    pub(super) fn finish(self, key: &str, blocks: &[Block]) -> Result<Vec<u8>, String> {
        match self {
            Self::Open(mut manifest) => {
                let mut stored = Vec::with_capacity(blocks.len());
                for (chunk, block) in manifest.chunks.iter_mut().zip(blocks) {
                    chunk.sha256 = block.sha256;
                    stored.push(block.len);
                }
                Ok(header(&manifest, &stored)?.0)
            }
            Self::Sealed(save, about) => save.finish(key, &about, blocks).map_err(String::from),
        }
    }
}

fn header(manifest: &SnapshotManifest, stored: &[u32]) -> Result<(Vec<u8>, Vec<u64>), String> {
    encode_packed_header(manifest, stored).map_err(|e| prefixed_err("encode CRANDSK3 header: ", e))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Rank {
    Person,
    Prepared,
    System,
}

pub(super) struct Source {
    pub(super) memory: Arc<dyn Memory>,
    pub(super) about: About,
    pub(super) rank: Rank,
    pub(super) only_free: bool,
    pub(super) version: u64,
    pub(super) entry: SnapshotStoreSlot,
}

impl Source {
    pub(super) fn program(copy: Copy) -> Self {
        let Copy {
            snap,
            key,
            image_size,
            home_write_seq,
            prepared,
        } = copy;
        let manifest = snap.manifest.clone();
        Self {
            rank: if prepared {
                Rank::Prepared
            } else {
                Rank::Person
            },
            only_free: false,
            version: manifest
                .platform
                .as_ref()
                .map_or(0, |platform| platform.image.version()),
            entry: SnapshotStoreSlot {
                app_key: key,
                image_size,
                home_write_seq,
                mem_mib: manifest.mem_mib,
                chunk_count: manifest.chunks.len() as u32,
                vcpu_count: manifest.vcpus.len() as u8,
                ..SnapshotStoreSlot::default()
            },
            about: About::Program(Box::new(manifest)),
            memory: snap,
        }
    }

    pub(super) fn system(system: System) -> Self {
        let System {
            memory,
            key,
            about,
            mem_mib,
            vcpus,
            only_free,
            ..
        } = system;
        Self {
            rank: Rank::System,
            only_free,
            version: 0,
            entry: SnapshotStoreSlot {
                app_key: key.into(),
                mem_mib,
                chunk_count: memory.chunks() as u32,
                vcpu_count: vcpus,
                ..SnapshotStoreSlot::default()
            },
            about: About::System(about),
            memory,
        }
    }
}
