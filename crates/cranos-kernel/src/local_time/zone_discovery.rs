use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};

use cranos_runtime::kernel_audio_acpi_native_hotpath::{
    extract_readdir_dir_names_into, format_ext4_vol_link_stack, write_service_vfs_path_bytes_into,
};
use cranos_runtime::time_zone::Zone;
use cranos_runtime::vfs_bridge::{OP_READDIR, OP_READLINK, STATUS_OK};
use cranos_runtime::zone_search::{self, Disks, LINK};

use crate::sync::SpinMutex;
use crate::ui_kit::Shared;
use crate::{cpu, ext4, kprintln, lock_screen, storage_bridge, system_config, system_ui, tools};

static FOUND: SpinMutex<Vec<Zone>> = SpinMutex::new(Vec::new());

static SEARCH: SpinMutex<Search> = SpinMutex::new(Search {
    question: Question::Wait,
    service: Service::NotAsked,
});

struct Search {
    question: Question,
    service: Service,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Question {
    Wait,
    Due,
    Asked,
    Done,
}

enum Service {
    NotAsked,
    Reads(Pin<Box<dyn Future<Output = Vec<Zone>> + Send>>),
    Asked,
}

/// Looks for the zone after the disks are ready, but only when the settings have none. The result goes
/// into the settings, so CranOS reads the files of a Linux system one time.
pub fn find_zone() {
    if system_config::time().zone.is_some() {
        SEARCH.lock().question = Question::Due;
        return;
    }
    let mut path_buf = [0u8; 64];
    let mut stack_zones = [Zone::UTC; 8];
    let mut stack_len = 0usize;
    let mut overflow: Vec<Zone> = Vec::new();
    for vol in 0..ext4::volume_count() {
        let Some(link_path) = format_ext4_vol_link_stack(vol, LINK, &mut path_buf) else {
            continue;
        };
        if let Some(target) = ext4::link_target(link_path)
            && let Some(zone) = Zone::from_link(&target)
        {
            if stack_len < stack_zones.len() {
                stack_zones[stack_len] = zone;
                stack_len += 1;
            } else {
                overflow.push(zone);
            }
        }
    }
    if stack_len > 0 {
        add_zones(&stack_zones[..stack_len]);
    }
    if !overflow.is_empty() {
        add_zones(&overflow);
    }
    SEARCH.lock().question = Question::Due;
}

fn add_zones(zones: &[Zone]) {
    for zone in zones {
        kprintln!(
            "[time] a Linux system on the disk uses the zone {}",
            zone.name()
        );
    }
    FOUND.lock().extend_from_slice(zones);
}

/// The zone of the Linux systems on this computer.
pub fn found_zone() -> Option<Zone> {
    zone_search::common(&FOUND.lock())
}

/// The Linux systems on this computer have different zones, so none of them counts.
pub fn zones_differ() -> bool {
    let found = FOUND.lock();
    !found.is_empty() && zone_search::common(&found).is_none()
}

/// Looks at the disks that only the storage service reads, once it runs. When no disk gives a zone, this
/// asks the person, once at each start. Returns `true` when the desktop changed.
pub fn poll(shared: &Shared) -> bool {
    let mut search = SEARCH.lock();
    if search.question == Question::Wait {
        return false;
    }
    match &mut search.service {
        Service::NotAsked
            if storage_bridge::is_service_ready() && system_config::time().zone.is_none() =>
        {
            search.service = Service::Reads(Box::pin(zones_of_service()));
        }
        Service::Reads(work) => {
            if let Poll::Ready(zones) = work.as_mut().poll(&mut Context::from_waker(Waker::noop()))
            {
                search.service = Service::Asked;
                add_zones(&zones);
                // The new zones can differ from the first one.
                if search.question == Question::Done {
                    search.question = Question::Due;
                }
            }
        }
        Service::NotAsked | Service::Asked => {}
    }
    if search.question == Question::Done {
        return false;
    }
    // The service can still find a zone.
    let later = matches!(search.service, Service::Reads(_))
        || (tools::is_storage_service_running() && !storage_bridge::is_service_ready());
    let chosen = system_config::time().zone;
    if later && chosen.is_none() {
        return false;
    }
    if let Some(zone) = chosen.or_else(found_zone) {
        search.question = Question::Done;
        if chosen.is_none() {
            system_config::guess(|config| config.time.zone = Some(zone));
        }
        let mut s = shared.borrow_mut();
        s.desktop.notices.list.answered(system_ui::TIME_ZONE);
        s.notify();
        return true;
    }
    // Nobody sees a question behind the lock screen.
    if search.question == Question::Asked || lock_screen::is_shown() {
        return false;
    }
    search.question = Question::Asked;
    let mut s = shared.borrow_mut();
    s.desktop.notices.list.ask(
        "The clock shows UTC. Choose your city.",
        system_ui::TIME_ZONE,
        cpu::now_nanos(),
    );
    s.notify();
    true
}

async fn zones_of_service() -> Vec<Zone> {
    let vols = storage_bridge::service_volumes();
    let mut zones = Vec::with_capacity(vols.len());
    for (volume, kind) in vols {
        if zone_search::needs_service(kind) {
            zones.extend(zone_search::zones(&ServiceDisks, &volume, kind).await);
        }
    }
    zones
}

struct ServiceDisks;

impl ServiceDisks {
    async fn ask(volume: &str, op: u16, limit: u32, path: &str) -> Option<Vec<u8>> {
        let mut req_path = Vec::with_capacity(1 + volume.len() + path.len());
        write_service_vfs_path_bytes_into(volume, path, &mut req_path);
        let reply =
            storage_bridge::execute_vfs2_rpc_async(volume, false, op, 0, limit, 0, 0, req_path)
                .await
                .ok()?;
        (reply.status == STATUS_OK).then_some(reply.payload)
    }
}

impl Disks for ServiceDisks {
    async fn link(&self, volume: &str, path: &str) -> Option<String> {
        String::from_utf8(Self::ask(volume, OP_READLINK, 0, path).await?).ok()
    }

    async fn folders(&self, volume: &str) -> Vec<String> {
        let Some(page) = Self::ask(volume, OP_READDIR, 64 * 1024, "").await else {
            return Vec::new();
        };
        let mut dirs = Vec::new();
        if extract_readdir_dir_names_into(&page, &mut dirs).is_err() {
            dirs.clear();
        }
        dirs
    }
}

/// Zone that the user chose, or the one of the Linux system, or UTC.
pub fn zone() -> Zone {
    system_config::time()
        .zone
        .or_else(found_zone)
        .unwrap_or(Zone::UTC)
}
