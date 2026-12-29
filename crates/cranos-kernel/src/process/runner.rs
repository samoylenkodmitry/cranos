use crate::{idt, sandbox, services::Services, smp};
use cranos_runtime::files;
use cranos_runtime::process::{self as abi, FRAME_CAP};
use cranos_runtime::scheduler::Budget;

use super::pages::{EXCHANGE, EXIT, NX, PAGE, STACK, STACK_LEN, WRITE};
use super::space::Space;

pub(super) struct Work {
    pub(super) budget: Budget,
    pub(super) event: u64,
    pub(super) context: Option<Box<idt::UserContext>>,
    pub(super) io: Option<(u64, crate::private_volume::Request)>,
}

#[derive(Default)]
pub struct Stats {
    pub turns: u64,
    /// Start times of user CPU slices on the shared monotonic clock.
    /// Both stay zero until the process first runs.
    pub first_turn_ns: u64,
    pub last_turn_ns: u64,
    pub frames: u64,
    pub yields: u64,
    pub cpu_ns: u64,
    pub longest_ns: u64,
    pub service_ns: u64,
    pub io_ns: u64,
    pub io_polls: u64,
}

pub struct Process {
    pub adaptive: bool,
    pub animate: bool,
    pub stats: Stats,
    pub(super) work: Option<Work>,
    pub(super) spare_context: Option<Box<idt::UserContext>>,
    pub(super) space: Space,
    pub(super) entry: u64,
    pub(super) stack: usize,
    pub(super) output: usize,
    pub(super) first: bool,
    pub(crate) services: Services,
    /// The end of the process drops a save that still runs.
    pub save: files::Save,
}

impl Process {
    /// Each attempt reads a consistent group of files. A concurrent save
    /// invalidates the snapshot. Limit retries so writes cannot pin a launch.
    pub async fn launch(file: String) -> Result<Self, String> {
        use crate::fat32;
        for attempt in 0..3 {
            let revision = fat32::settled().await;
            let result = async {
                let mut directory = fat32::Snapshot::open("/esp/EFI/cranos").await?;
                let data = directory.file(&file, abi::IMAGE_LIMIT).await?;
                let files = directory.file("DATA.CFG", 4096).await.unwrap_or_default();
                let audio = directory.file("AUDIO.CFG", 4096).await.unwrap_or_default();
                let backup = directory.file("BACKUP.ID", 64).await.unwrap_or_default();
                Ok::<_, &'static str>((data, files, audio, backup))
            }
            .await;
            if revision != fat32::revision() {
                crate::kprintln!(
                    "[process] {} invalidated launch attempt={}",
                    file,
                    attempt + 1
                );
                continue;
            }
            let (data, files, audio, backup) = result?;
            let process = Self::load(&file, &data, &files, &audio, &backup)?;
            crate::kprintln!(
                "[process] {} loaded bytes={} private={}",
                file,
                data.len(),
                process.bytes()
            );
            return Ok(process);
        }
        Err("installation changed repeatedly during launch".into())
    }

    fn load(
        file: &str,
        bytes: &[u8],
        data_policy: &[u8],
        audio_policy: &[u8],
        backup: &[u8],
    ) -> Result<Self, String> {
        if !smp::lapic_timer_ready() || !sandbox::process_ready() {
            return Err("process requires NX and the preemption timer".into());
        }
        let image = abi::image(bytes)?;
        let mut space = Space::new()?;
        let exit = space.map(EXIT, PAGE, 0)?;
        space.region_bytes_mut(exit)[..4].copy_from_slice(&[0xcd, 0x80, 0x0f, 0x0b]);
        for s in &image.segments {
            let protection = if s.executable {
                0
            } else if s.writable {
                WRITE | NX
            } else {
                NX
            };
            let i = space.map(s.start, s.len, protection)?;
            space.region_bytes_mut(i)[..s.file_len]
                .copy_from_slice(&bytes[s.file..s.file + s.file_len]);
        }
        let stack = space.map(STACK, STACK_LEN, WRITE | NX)?;
        let output = space.map(EXCHANGE, FRAME_CAP, WRITE | NX)?;
        Ok(Self {
            space,
            entry: image.entry,
            stack,
            output,
            first: true,
            services: Services::open(file, bytes, data_policy, audio_policy, backup),
            save: files::Save::None,
            work: None,
            spare_context: None,
            stats: Stats::default(),
            adaptive: false,
            animate: false,
        })
    }

    pub fn bytes(&self) -> usize {
        self.space.bytes()
    }

    pub fn busy(&self) -> bool {
        self.work.is_some()
    }

    pub fn waiting_for_io(&self) -> bool {
        self.work.as_ref().is_some_and(|work| work.io.is_some())
    }

    pub fn submit(&mut self, event: u64) {
        debug_assert!(!self.busy());
        self.work = Some(Work {
            budget: Budget::new(self.first),
            event,
            context: None,
            io: None,
        });
    }
}
