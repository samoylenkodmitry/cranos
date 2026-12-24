//! Carries out [`cranos_runtime::reopen`]: lists the open programs at the end of a session, keeps the
//! list on the boot volume, opens the programs at the next start and moves their windows.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::copy_loss::Loss;
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::reopen::{
    self, Fate, Gate, Item, MAX_FILE, Memory, Now, Open, Place, Places, Plan, Queue, Step, Store,
};
use cranos_runtime::session_end::Disks;
use cranos_runtime::surface::Binding;
use cranos_runtime::system_config::{BootApp, container_key};

use crate::cpu::now_nanos;
use crate::desktop::{AppId, DesktopState, WindowState};
use crate::live_window::{self, Running};
use crate::read_later::{Look, read_later};
use crate::sync::SpinMutex;
use crate::{fat32, home_mark, session_end, vm_snapshot_store, zygote_bridge};

const PATH: &str = "/esp/EFI/cranos/REOPEN.DAT";

/// The programs of the session that ends now.
static PLAN: SpinMutex<Option<Plan>> = SpinMutex::new(None);
static QUEUE: SpinMutex<Queue> = SpinMutex::new(Queue::new());
/// The entry of the last opened program.
static LAST: SpinMutex<Option<usize>> = SpinMutex::new(None);
static PLACES: SpinMutex<Places> = SpinMutex::new(Places::new());
/// The windows that had their turn.
static PLACED: SpinMutex<Vec<HostWindowId>> = SpinMutex::new(Vec::new());
/// These copies work once. See [`works_once`].
static ONCE: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());
/// The programs that wait for the person, because the disk with their memory is missing.
static QUESTIONS: SpinMutex<Vec<Question>> = SpinMutex::new(Vec::new());
/// The closed programs that lose their memory in this end of the session.
static LOST: SpinMutex<Vec<(String, Loss)>> = SpinMutex::new(Vec::new());
/// The write that empties the list. The disk can have the old one until the write succeeds.
static EMPTIED: SpinMutex<Option<u64>> = SpinMutex::new(None);
/// The disk was too slow for this write.
const NEVER: u64 = u64::MAX;

#[derive(Clone)]
pub struct Question {
    pub item: Item,
    /// The person clicked "Start New" and confirms the loss now.
    pub confirms: bool,
}

/// CranOS can keep the memory of this program for the next start.
fn can_return(guest: &Running) -> bool {
    guest.entry.is_some() && home_mark::can_keep(guest.id.surface) && vm_snapshot_store::takes_copies()
}

/// The programs of the guests. The window of a build comes back with nothing.
fn guests() -> Vec<Running> {
    let mut list = live_window::running();
    list.retain(|guest| guest.app && crate::app_installer::builder_job_for_session(guest.id.instance) == 0);
    list
}

/// The lines below the question of "Save and Shut Down" and of a restart with programs that come back.
pub fn promise() -> Vec<String> {
    let mut programs: Vec<(String, Fate)> = Vec::new();
    for guest in guests() {
        if zygote_bridge::is_zygote_host(guest.id) {
            for (_, name, entry) in zygote_bridge::programs_of(&live_window::catalog(), guest.id) {
                programs.push((name, if entry.is_some() { Fate::New } else { Fate::Ends }));
            }
            continue;
        }
        let fate = match guest.entry {
            _ if can_return(&guest) && !guest.hangs => Fate::Returns,
            Some(_) => Fate::New,
            None => Fate::Ends,
        };
        programs.push((guest.name, fate));
    }
    let mut lines = reopen::promise(&programs);
    if crate::svm_uefi::is_running() {
        lines.push("Windows shuts down and does not come back.".into());
    }
    lines
}

fn window_place(window: &WindowState, common: bool) -> Place {
    let rect = if window.maximized { window.saved_rect } else { window.rect };
    Place {
        title: String::new(),
        x: rect.x,
        y: rect.y,
        w: rect.w,
        h: rect.h,
        maximized: window.maximized,
        minimized: window.minimized,
        workspace: window.workspace,
        common,
    }
}

/// Lists the open programs, the last used one last.
pub fn plan(desktop: &DesktopState) -> Plan {
    let catalog = live_window::catalog();
    let windows = live_window::placed_windows();
    let common = Some(&desktop.windows[AppId::Guest.index()]).filter(|window| window.open);
    let mut programs = Vec::new();
    let mut add = |guest, key: String, item| {
        let before = Some(&key).filter(|key| !key.is_empty()).and_then(|key| vm_snapshot_store::number(key));
        programs.push(Open { guest, key, item, before, saves: false });
    };
    for id in &desktop.z_order {
        let window = &desktop.windows[id.index()];
        if let Some(app) = id.to_builtin_boot_app().filter(|_| window.open) {
            let places = alloc::vec![window_place(window, false)];
            let item = Item { label: app.id().into(), places, ..Item::usual(BootApp::Builtin(app)) };
            add(None, String::new(), item);
        }
    }
    let places = |guest: Binding, launch: Option<u32>| -> Vec<Place> {
        let own = windows.iter().filter(|w| w.guest == guest && launch.is_none_or(|launch| w.launch == launch));
        let own: Vec<Place> = own.map(|w| w.place.clone()).collect();
        if own.is_empty() { common.map(|window| window_place(window, true)).into_iter().collect() } else { own }
    };
    for guest in guests() {
        if zygote_bridge::is_zygote_host(guest.id) {
            for (launch, label, entry) in zygote_bridge::programs_of(&catalog, guest.id) {
                let Some(entry) = entry.and_then(|entry| catalog.get(entry)) else { continue };
                let app = BootApp::Container(container_key(entry));
                let places = places(guest.id, Some(launch));
                // Its group has the saved home. The program itself never has a copy.
                add(None, String::new(), Item { label, places, ..Item::usual(app) });
            }
        } else if let Some(entry) = guest.entry.and_then(|entry| catalog.get(entry)) {
            let item = Item {
                app: BootApp::Container(container_key(entry)),
                label: guest.name,
                temporary: !guest.saved,
                memory: Memory::New,
                places: places(guest.id, None),
            };
            add(Some(guest.id.surface), memory_name(entry, !guest.saved), item);
        }
    }
    Plan::new(programs)
}

fn memory_name(entry: &Entry, temporary: bool) -> String {
    if temporary { session_end::temporary_memory_name(entry) } else { session_end::memory_name(entry) }
}

pub fn begin(plan: Plan) {
    *PLAN.lock() = Some(plan);
    vm_snapshot_store::prepare_for_copies();
}

/// The program comes back at the next start with its memory.
pub fn returns(guest: &Running) -> bool {
    PLAN.lock().as_ref().is_some_and(|plan| plan.has(guest.id.surface)) && can_return(guest)
}

/// The guest got an order to end.
pub fn ends(surface: u64, saves: bool) {
    if let Some(plan) = PLAN.lock().as_mut() {
        plan.ends(surface, saves);
    }
}

/// The copies that must stay in the store until the next start.
pub fn copies() -> Vec<String> {
    PLAN.lock().as_ref().map_or_else(Vec::new, Plan::keys)
}

/// Writes the list after the last copy. Returns what holds the last eject.
pub fn before_eject() -> Option<Disks> {
    let mut guard = PLAN.lock();
    let notes = notes();
    let Some(plan) = guard.as_mut() else {
        LOST.lock().clear();
        let old = EMPTIED.lock().take().is_some_and(|number| !matches!(emptied(number), None | Some(true)));
        if old || !notes.is_empty() {
            let _ = write(&[], &notes);
        }
        return None;
    };
    loop {
        match plan.gate(vm_snapshot_store::saved_number) {
            Gate::Open => return None,
            Gate::Unlisted => return Some(Disks::Unlisted),
            Gate::Lost(names) => {
                let full = plan.keys().iter().any(|key| vm_snapshot_store::found_no_place(key));
                return Some(Disks::Lost { names, full });
            }
            Gate::Write(items) => plan.writes(write(&items, &notes)),
            Gate::Writing(number) => match fat32::result(number) {
                None => return Some(Disks::Saving),
                Some(result) => {
                    crate::kprintln!("[reopen] the list on the disk: {result:?}");
                    plan.written(result.is_ok());
                }
            },
        }
    }
}

/// A closed program loses its memory, and the computer turns off before a person can read about it. The
/// next start says it. The panel names the programs of the list itself.
pub fn note_lost(key: &str, loss: Loss) {
    let listed = copies().iter().any(|own| own == key);
    let mut lost = LOST.lock();
    if !listed && !lost.iter().any(|(other, _)| other == key) {
        lost.push((key.into(), loss));
    }
}

fn notes() -> Vec<String> {
    let label = |key: &str| crate::vm_snapshot_host::program_label(key);
    LOST.lock().iter().filter_map(|(key, loss)| Some(loss.text(&label(key)?))).collect()
}

pub fn go_without() {
    if let Some(plan) = PLAN.lock().as_mut() {
        plan.go_without();
    }
}

/// The end was cancelled. The programs that closed without a question open again.
pub fn cancel() {
    let plan = PLAN.lock().take();
    // The computer stays on, so the desktop can say it now.
    for (key, loss) in core::mem::take(&mut *LOST.lock()) {
        crate::vm_snapshot_host::tell_kept(&key, loss);
    }
    let Some(plan) = plan else { return };
    if plan.has_written() {
        empty();
    }
    // A program that still ends would hold the others.
    let mut items: Vec<Item> = plan.back().collect();
    items.sort_by_key(|item| entry_of(&item.app).is_some_and(live_window::is_program_running));
    let mut queue = QUEUE.lock();
    items.into_iter().for_each(|item| queue.add(item));
}

/// Gives the list to the writer of the boot volume. Returns the number of the write.
fn write(items: &[Item], notes: &[String]) -> Option<u64> {
    crate::kprintln!("[reopen] the list gets {} program(s)", items.len());
    fat32::save(PATH, &reopen::encode(items, notes)).ok()?;
    Some(fat32::number())
}

fn empty() {
    *EMPTIED.lock() = Some(write(&[], &[]).unwrap_or(NEVER));
}

/// The result of the write that empties the list. `None`: the disk still works on it.
fn emptied(number: u64) -> Option<bool> {
    if number == NEVER { Some(false) } else { Some(fat32::result(number)?.is_ok()) }
}

/// The writer tells the person about each file that is not on the disk. The list has its own texts.
pub fn is_list(path: &str) -> bool {
    path.rsplit('/').next().is_some_and(|name| name.eq_ignore_ascii_case("REOPEN.DAT"))
}

/// The list of the last end on its way from the disk. It leaves the disk before a program opens, so a
/// crash at the start does not repeat.
pub struct LastList {
    look: Look<Option<Vec<u8>>>,
    items: Vec<Item>,
}

impl LastList {
    pub fn new() -> Self {
        let mut look = Look::new();
        look.start(read_later(|| fat32::read_file(PATH, MAX_FILE).ok()));
        Self { look, items: Vec::new() }
    }

    /// Returns true when the programs of the list can open.
    pub fn poll(&mut self) -> bool {
        if self.look.is_running() {
            let Some(file) = self.look.poll() else { return false };
            let (items, notes) = file.and_then(|file| reopen::decode(&file)).unwrap_or_default();
            if items.is_empty() && notes.is_empty() {
                return true;
            }
            notes.iter().for_each(|note| tell(note));
            empty();
            self.items = items;
        }
        let Some(done) = EMPTIED.lock().map_or(Some(true), emptied) else { return false };
        if done {
            let mut queue = QUEUE.lock();
            core::mem::take(&mut self.items).into_iter().for_each(|item| queue.add(item));
            crate::kprintln!("[reopen] the list on the disk is empty");
        } else if !self.items.is_empty() {
            tell("CranOS cannot write to its boot disk, so it did not reopen your programs. Their memory is still saved.");
        }
        true
    }
}

/// The program is on the list, so it does not open a second time at the start.
pub fn opens(app: &BootApp) -> bool {
    QUEUE.lock().has(app) || QUESTIONS.lock().iter().any(|question| question.item.app == *app)
}

fn tell(text: &str) {
    crate::kprintln!("[reopen] {text}");
    zygote_bridge::set_notice(text.into());
}

fn entry_of(app: &BootApp) -> Option<usize> {
    let BootApp::Container(key) = app else { return None };
    live_window::catalog().iter().position(|entry| container_key(entry) == *key)
}

/// Returns the next program to open. The caller opens it and calls [`opened`] or [`later`].
pub fn next() -> Option<Item> {
    let mut queue = QUEUE.lock();
    let item = queue.next()?;
    let entry = entry_of(&item.app);
    let runs = entry.is_some_and(live_window::is_program_running);
    let settled = LAST.lock().is_none_or(|last| {
        let running = live_window::running();
        running.iter().find(|guest| guest.entry == Some(last)).is_none_or(|guest| guest.open)
    });
    let store = match (item.memory, entry) {
        (Memory::Copy(_), Some(entry)) => {
            let catalog = live_window::catalog();
            vm_snapshot_store::look(&memory_name(&catalog[entry], item.temporary))
        }
        // The programs of a missing disk leave the catalog.
        (Memory::Copy(_), None) => Store::Missing,
        _ => Store::Open(None),
    };
    let (is_copy, step) = (item.memory != Memory::Usual, queue.poll(Now { ns: now_nanos(), store, runs, settled })?);
    drop(queue);
    match step {
        Step::Open(item) => return Some(item),
        Step::Ask(item) => QUESTIONS.lock().push(Question { item, confirms: false }),
        Step::Leave(item) if is_copy => tell(&format!(
            "{0} did not open, because its memory from the last shutdown is not there any more. Open {0} yourself.",
            item.label
        )),
        Step::Leave(_) => {}
    }
    None
}

/// The program cannot open yet.
pub fn later(item: Item) {
    QUEUE.lock().later(item);
}

/// Prepares the memory of a program that opens now.
pub fn prepare(item: &Item, entry: &Entry) {
    let name = memory_name(entry, item.temporary);
    match item.memory {
        Memory::Usual => {}
        Memory::New => session_end::forget_memory(&name),
        Memory::Copy(_) => ONCE.lock().push(name),
    }
}

/// The program opens. Its windows get their old places.
pub fn opened(item: Item) {
    *LAST.lock() = entry_of(&item.app);
    if let BootApp::Container(key) = &item.app {
        let own = item.places.into_iter().filter(|place| !place.common).collect();
        PLACES.lock().expect(key, own, now_nanos());
    }
}

/// The copy of this program belongs to one start. Another start must not continue from it again. This
/// also holds for a program that a person opens while the old list is still on the disk.
pub fn works_once(key: &str) -> bool {
    let mut once = ONCE.lock();
    let at = once.iter().position(|name| name == key);
    at.map(|at| once.swap_remove(at)).is_some() || EMPTIED.lock().is_some_and(|number| emptied(number) != Some(true))
}

/// Moves the new windows of the opened programs. `area`: the size of the work area.
pub fn place_windows(area: (f32, f32)) {
    if PLACES.lock().is_empty(now_nanos()) {
        PLACED.lock().clear();
        return;
    }
    let catalog = live_window::catalog();
    for window in live_window::placed_windows() {
        let mut placed = PLACED.lock();
        if placed.contains(&window.id) {
            continue;
        }
        placed.push(window.id);
        drop(placed);
        let Some(entry) = entry_of_window(&catalog, window.guest, window.launch) else { continue };
        let key = container_key(&catalog[entry]);
        let place = PLACES.lock().take(&key, &window.place.title, window.resizable, now_nanos());
        if let Some(place) = place {
            live_window::give_place(window.id, place, area);
        }
    }
}

fn entry_of_window(catalog: &[Entry], guest: Binding, launch: u32) -> Option<usize> {
    if zygote_bridge::is_zygote_host(guest) {
        let programs = zygote_bridge::programs_of(catalog, guest);
        return programs.into_iter().find(|program| program.0 == launch)?.2;
    }
    live_window::running().into_iter().find(|running| running.id == guest)?.entry
}

/// Gives a window of the desktop its old place.
pub fn place_builtin(desktop: &mut DesktopState, id: AppId, place: &Place) {
    if place.workspace < 2 && desktop.windows[id.index()].workspace != place.workspace {
        desktop.move_to_workspace(id, place.workspace);
    }
    desktop.set_rect(id, place.x, place.y, place.w, place.h);
    if place.maximized {
        desktop.toggle_maximize(id);
    }
    if place.minimized {
        desktop.minimize(id);
    }
}

pub fn question() -> Option<Question> {
    QUESTIONS.lock().first().cloned()
}

/// "Start New" asks once more. Every other answer keeps the saved memory.
pub fn answer(starts_new: bool) {
    let mut questions = QUESTIONS.lock();
    let Some(question) = questions.first_mut() else { return };
    match (question.confirms, starts_new) {
        (false, true) => question.confirms = true,
        (true, false) => question.confirms = false,
        (false, false) => {
            questions.remove(0);
        }
        (true, true) => {
            let item = questions.remove(0).item;
            QUEUE.lock().add(Item { memory: Memory::New, ..item });
        }
    }
}
