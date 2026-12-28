//! The end of a session: restart or power off. One program ends by the same rules.
//!
//! Every program gets a request to end and has time to save. Then the disks save and the computer
//! restarts or turns off. The kernel calls [`SessionEnd::update`] on each pass with the programs that
//! still run and carries out the returned steps. Nothing here waits.
//!
//! Only this module decides that a program ends by force. It does so after a click of the person, or when
//! a guest has not answered for [`SILENT_STOP_NS`]. Each click allows one step: the program gets the
//! signal to end, then its guest writes its files without it, then the guest stops. A silent guest also
//! gets the time to write its files, because it can wait for a slow disk.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::openai_sse::push_u64_dec;

const SECOND: u64 = 1_000_000_000;
/// From here on the panel says that a guest writes slowly, and a click allows the next step.
pub const SLOW_SAVE_NS: u64 = 10 * SECOND;
/// From here on the panel says that a guest does not answer.
pub const SILENT_NS: u64 = 10 * SECOND;
/// A guest that has not answered for this time gets the order to write its files, without a click. When
/// it stays silent for the same time again, it stops.
pub const SILENT_STOP_NS: u64 = 30 * SECOND;
/// The most time that one pass adds to the silence of a guest. A desktop that stands still asks no
/// guest, so a longer pass says nothing about the guests.
pub const PASS_NS: u64 = SECOND / 4;
/// The time for a caller without a person. A silent guest ends before. For [`Origin::Remote`] it starts again when
/// a window or a program closes and when a person uses the computer.
pub const UNATTENDED_NS: u64 = 75 * SECOND;
/// The watchdog finishes at this time also with a program or a disk that still works.
pub const WATCHDOG_NS: u64 = 105 * SECOND;
/// From here on the person can restart without a disk that still saves.
pub const SLOW_DISK_NS: u64 = 30 * SECOND;
/// A program that stays open for this time after its request comes to the front. It can show a question.
pub const SHOW_NS: u64 = 3 * SECOND;
/// From here on the panel says that a program without a new picture does not answer.
pub const REACT_NS: u64 = 10 * SECOND;
/// The panel of one program appears after this time. Most programs close earlier.
pub const QUIET_NS: u64 = 8 * SECOND;
/// CranOS forgets the wish to quit a program that stays open for this time. Its question had the
/// answer "Cancel", or nobody is there.
pub const QUIT_NS: u64 = 60 * SECOND;
/// A program without a window for this time has closed. A shorter gap can be a change of windows.
pub const CLOSED_NS: u64 = SECOND;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Goal {
    /// The firmware starts `entry` next. A cancelled restart forgets it.
    Restart {
        entry: Option<u16>,
    },
    PowerOff,
    /// One program ends and the computer goes on. The caller passes only this program.
    Quit,
}

impl Goal {
    pub const fn verb(self) -> &'static str {
        match self {
            Self::Restart { .. } => "Restart",
            Self::PowerOff => "Shut Down",
            Self::Quit => "Quit",
        }
    }
}

/// Who asked for the end. It decides what happens when a program does not end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// Waits for a click.
    Person,
    /// Stops after [`UNATTENDED_NS`] without a change and reports the names.
    Remote,
    /// Restarts in every case, because nobody uses the computer.
    Watchdog,
}

/// How a program can end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// It takes a request and may refuse it. After its last window or after a click it gets the signal
    /// to end.
    Request,
    /// It takes no request, but its guest can write its files. `kept`: CranOS also copies its memory
    /// to the disk, so the program comes back at the next start. Otherwise the person decides.
    Snapshot { kept: bool },
    /// It takes no request and CranOS cannot keep its memory. Its guest passes on the signal to end. The
    /// person decides about it.
    Signal,
    /// It takes no request and has no snapshot. It ends by itself or by force.
    Nothing,
}

/// A program that runs now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    /// The number of this run. Another run of the same program has another number.
    pub id: u64,
    pub name: String,
    pub way: Way,
    /// The time of its last sign of life, or of its start.
    pub alive_ns: u64,
    /// A window is open. The guest can run on after the last one.
    pub open: bool,
    /// The display program of the guest goes on after [`Step::End`]. The one of an older Linux image does
    /// not know this order, so the guest would run on without a window.
    pub ignores_end: bool,
    /// A number that changes with each new picture of its windows. `None`: the desktop has no window
    /// that it can show.
    pub picture: Option<u64>,
}

/// Borrowed per-pass snapshot of a running program for zero-allocation [`SessionEnd::update_refs_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramRef<'a> {
    pub id: u64,
    pub name: &'a str,
    pub way: Way,
    pub alive_ns: u64,
    pub open: bool,
    pub ignores_end: bool,
    pub picture: Option<u64>,
}

impl<'a> From<&'a Program> for ProgramRef<'a> {
    #[inline]
    fn from(program: &'a Program) -> Self {
        Self {
            id: program.id,
            name: program.name.as_str(),
            way: program.way,
            alive_ns: program.alive_ns,
            open: program.open,
            ignores_end: program.ignores_end,
            picture: program.picture,
        }
    }
}

/// Why the volumes cannot save yet. Each reason ends by itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hold {
    /// The memory of this closed program goes to a disk.
    Copy(String),
    /// The list of the kept programs goes to a disk.
    List,
    /// The old memory of closed programs leaves a disk.
    OldMemory,
    /// CranOS makes the file for the memory of closed programs, or makes it larger.
    File,
    /// A program that CranOS started without a person ends.
    Prepared,
}

impl Hold {
    fn write_what(&self, out: &mut String) {
        match self {
            Self::Copy(name) => {
                out.push_str(name);
                out.push_str(" is being saved and comes back at the next start.");
            }
            Self::List => out.push_str("CranOS saves the list of the closed programs."),
            Self::OldMemory => {
                out.push_str("CranOS deletes old memory of closed programs from the disk.");
            }
            Self::File => {
                out.push_str("CranOS makes room on the disk for the memory of closed programs.");
            }
            Self::Prepared => {
                out.push_str("CranOS ends a program that it started in the background.");
            }
        }
    }

    fn write_line(&self, out: &mut String) {
        self.write_what(out);
        match self {
            Self::List => out.push_str(" Without this a program that has quit can come back."),
            Self::OldMemory => out.push_str(" Without this a part of it stays there."),
            Self::Copy(_) | Self::File | Self::Prepared => {}
        }
    }

    fn what(&self) -> String {
        let mut out = String::with_capacity(96);
        self.write_what(&mut out);
        out
    }

    fn assign_into(&mut self, src: &Self) {
        match (self, src) {
            (Self::Copy(dst_name), Self::Copy(src_name)) => dst_name.clone_from(src_name),
            (dst, src) => *dst = src.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Disks {
    /// Nothing has to be saved, or everything is saved.
    Clean,
    /// Changes can be in memory. [`Step::Eject`] starts the save.
    InUse,
    /// The volumes save after this. The list has at least one reason.
    Held(Vec<Hold>),
    Saving,
    /// A text for the person.
    Failed(String),
}

impl Disks {
    fn assign_from(&mut self, src: &Self) {
        match (self, src) {
            (Self::Held(dst), Self::Held(src_holds)) => {
                for (d, s) in dst.iter_mut().zip(src_holds.iter()) {
                    d.assign_into(s);
                }
                if dst.len() > src_holds.len() {
                    dst.truncate(src_holds.len());
                } else {
                    for s in &src_holds[dst.len()..] {
                        dst.push(s.clone());
                    }
                }
            }
            (Self::Failed(dst), Self::Failed(src_msg)) => dst.clone_from(src_msg),
            (dst, src) => *dst = src.clone(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Ask the windows to close. Change nothing when the program refuses.
    Ask(u64),
    /// Take back the request.
    GoOn(u64),
    /// Bring its window to the front. The person answers its question there.
    Show(u64),
    /// Let the guest write its files, copy its memory, then end the guest.
    Save(u64),
    /// Let the guest write its files, then end the guest. The program itself saves nothing more.
    Write(u64),
    /// Signal the program to end. Its guest waits while the program writes files, then syncs and ends.
    End(u64),
    /// Drop the guest.
    Stop(u64),
    /// Save the volumes of the storage service and stop it.
    Eject,
    /// End everything in [`Disks::Held`] at once. The programs without a copy start new.
    DropCopies,
    Finish(Goal),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    New,
    Asked,
    // A silent guest has the order to write its files.
    Waking { since: u64 },
    // The guest gets a copy of its memory and ends.
    Keeping { since: u64 },
    Saving { since: u64 },
    Ending { since: u64 },
    Stopped,
}

#[derive(Clone, Debug)]
struct Member {
    program: Program,
    stage: Stage,
    // The person saw this name and clicked "Restart Anyway". The next step uses this up.
    consent: bool,
    // The time without a sign of life, and without a window. See `PASS_NS`.
    silent_ns: u64,
    closed_ns: u64,
    // The time in which only the person can decide, and the picture at its begin.
    waits_ns: u64,
    seen: Option<u64>,
    // Whether `Step::Ask` was already sent while the program had an open window.
    asked_open: bool,
}

impl Member {
    fn new_from_ref(program: ProgramRef<'_>) -> Self {
        Self {
            program: Program {
                id: program.id,
                name: String::from(program.name),
                way: program.way,
                alive_ns: program.alive_ns,
                open: program.open,
                ignores_end: program.ignores_end,
                picture: program.picture,
            },
            stage: Stage::New,
            consent: false,
            silent_ns: 0,
            closed_ns: 0,
            waits_ns: 0,
            seen: program.picture,
            asked_open: false,
        }
    }

    fn take_ref(&mut self, now: u64, passed: u64, program: ProgramRef<'_>) {
        if program.alive_ns > self.program.alive_ns {
            self.silent_ns = 0;
        }
        self.silent_ns = (self.silent_ns + passed).min(now.saturating_sub(program.alive_ns));
        self.closed_ns = if program.open {
            0
        } else {
            self.closed_ns + passed
        };
        self.waits_ns += passed;
        self.program.id = program.id;
        if self.program.name != program.name {
            self.program.name.clear();
            self.program.name.push_str(program.name);
        }
        self.program.way = program.way;
        self.program.alive_ns = program.alive_ns;
        self.program.open = program.open;
        self.program.ignores_end = program.ignores_end;
        self.program.picture = program.picture;
    }

    fn is_left_over(&self) -> bool {
        self.program.ignores_end && !self.program.open
    }

    fn can_show(&self) -> bool {
        self.is_undecided() && self.program.open && self.program.picture.is_some()
    }

    fn does_not_react(&self) -> bool {
        self.stage == Stage::Asked
            && self.waits_ns >= REACT_NS
            && self.program.picture.is_some()
            && self.program.picture == self.seen
    }

    fn advance(&mut self, now: u64) -> Option<Step> {
        let id = self.program.id;
        let consent = self.consent;
        let silent = self.silent_ns;
        let closed = self.stage == Stage::Asked && self.closed_ns >= CLOSED_NS;
        let (stage, step) = match (self.stage, self.program.way) {
            (Stage::Stopped, _) => return None,
            (Stage::Ending { .. }, _) if self.is_left_over() => {
                (Stage::Saving { since: now }, Step::Write(id))
            }
            (Stage::Saving { since }, _)
                if self.is_left_over() && now.saturating_sub(since) >= SILENT_STOP_NS =>
            {
                (Stage::Stopped, Step::Stop(id))
            }
            // The display of such a guest can end before its files are on the disk, so its silence says
            // nothing.
            (Stage::Ending { .. }, _) if consent => (Stage::Saving { since: now }, Step::Write(id)),
            (Stage::Keeping { .. } | Stage::Saving { .. }, _) if consent => {
                (Stage::Stopped, Step::Stop(id))
            }
            // CranOS cannot keep the memory after all. The program runs on and gets a request, if it can
            // take one. Without a window the guest ends now.
            (Stage::Keeping { .. }, way)
                if way != (Way::Snapshot { kept: true }) && self.program.open =>
            {
                self.stage = Stage::New;
                self.asked_open = false;
                return None;
            }
            (Stage::Ending { .. } | Stage::Keeping { .. } | Stage::Saving { .. }, _) => {
                return None;
            }
            // The guest answers again and writes its files. From here on only a click ends it.
            (Stage::Waking { since }, _) if !consent && self.program.alive_ns > since => {
                self.stage = Stage::Saving { since };
                return None;
            }
            (Stage::Waking { .. }, _) if consent || silent >= SILENT_STOP_NS => {
                (Stage::Stopped, Step::Stop(id))
            }
            (Stage::Waking { .. }, _) => return None,
            (_, Way::Nothing) if consent => (Stage::Stopped, Step::Stop(id)),
            // A silent guest has no use for a request. It can still have changes in memory.
            _ if silent >= SILENT_STOP_NS || (consent && silent >= SILENT_NS) => {
                self.silent_ns = 0;
                (Stage::Waking { since: now }, Step::Write(id))
            }
            (_, Way::Request) if consent || closed => (Stage::Ending { since: now }, Step::End(id)),
            (_, Way::Signal) if consent => (Stage::Ending { since: now }, Step::End(id)),
            (Stage::New, Way::Request) => {
                self.waits_ns = 0;
                self.seen = self.program.picture;
                self.asked_open = self.program.open;
                (Stage::Asked, Step::Ask(id))
            }
            // A close sent while the program was still starting (no window mapped yet) could not
            // reach any window; re-send once as soon as the first window appears.
            (Stage::Asked, Way::Request) if !self.asked_open && self.program.open => {
                self.waits_ns = 0;
                self.seen = self.program.picture;
                self.asked_open = true;
                (Stage::Asked, Step::Ask(id))
            }
            (_, Way::Snapshot { kept: true }) => (Stage::Keeping { since: now }, Step::Save(id)),
            (_, Way::Snapshot { .. }) if consent => (Stage::Saving { since: now }, Step::Write(id)),
            _ => return None,
        };
        self.stage = stage;
        self.consent = false;
        Some(step)
    }

    fn takes_consent(&self, now: u64) -> bool {
        match self.stage {
            Stage::New | Stage::Asked => !self.consent,
            Stage::Waking { since }
            | Stage::Ending { since }
            | Stage::Keeping { since }
            | Stage::Saving { since } => !self.consent && now.saturating_sub(since) >= SLOW_SAVE_NS,
            Stage::Stopped => false,
        }
    }

    fn is_undecided(&self) -> bool {
        !self.consent && matches!(self.stage, Stage::New | Stage::Asked)
    }

    fn quit_status(&self, now: u64) -> &'static str {
        match (self.stage, self.program.way) {
            (Stage::Stopped, _) => "It ends now.",
            (Stage::Waking { .. }, _) => "It does not answer. It gets time to write its files.",
            (Stage::Ending { since } | Stage::Keeping { since } | Stage::Saving { since }, _)
                if now.saturating_sub(since) >= SLOW_SAVE_NS =>
            {
                "It still saves its files. Without this its last changes are lost."
            }
            (Stage::Ending { .. }, _) => "It saves its work and ends.",
            (Stage::Keeping { .. } | Stage::Saving { .. }, _) => "It saves its files and ends.",
            _ if self.silent_ns >= SILENT_NS || self.does_not_react() => "It does not answer.",
            (_, Way::Request) => {
                "It has not closed yet. It can wait for your answer in its window."
            }
            (_, Way::Snapshot { .. } | Way::Signal | Way::Nothing) => {
                "CranOS cannot ask it to save its work. Force Quit loses the unsaved work."
            }
        }
    }

    fn status(&self, now: u64) -> &'static str {
        match (self.stage, self.program.way) {
            (Stage::Stopped, _) => "ends now",
            (Stage::Waking { .. }, _) => "does not answer. It gets time to write its files",
            (Stage::Ending { since } | Stage::Keeping { since } | Stage::Saving { since }, _)
                if now.saturating_sub(since) >= SLOW_SAVE_NS =>
            {
                "still saves its files. Without this its last changes are lost"
            }
            (Stage::Ending { .. }, _) => "saves its work and ends",
            (Stage::Keeping { .. }, _) => "is being saved and comes back at the next start",
            (Stage::Saving { .. }, _) => "saves its files and ends",
            _ if self.silent_ns >= SILENT_NS || self.does_not_react() => "does not answer",
            (_, Way::Request) => "has not closed yet",
            (_, Way::Snapshot { .. } | Way::Signal) => {
                "still runs. CranOS cannot ask it to save its work"
            }
            (_, Way::Nothing) => "still runs. CranOS cannot ask it to end",
        }
    }

    fn write_view_line(&self, now: u64, out: &mut String) {
        out.clear();
        out.push_str(&self.program.name);
        out.push(' ');
        out.push_str(self.status(now));
        out.push('.');
    }
}

#[derive(Clone, Debug)]
enum Phase {
    Programs,
    Disks {
        since: u64,
        anyway: bool,
        drop_copies: bool,
    },
    Finished,
}

#[derive(Clone, Debug)]
struct Run {
    goal: Goal,
    origin: Origin,
    began: u64,
    seen: u64,
    moved: u64,
    phase: Phase,
    members: Vec<Member>,
    front: Option<u64>,
    disks: Disks,
}

/// How the last request ended without a restart.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Outcome {
    #[default]
    None,
    Cancelled,
    /// No person was there to decide about these programs, or about this disk.
    OutOfTime(Vec<String>),
}

/// What the panel shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    pub goal: Goal,
    pub title: String,
    /// Each line starts with the name of the program, or the title has the name.
    pub lines: Vec<String>,
    /// The label of the button that keeps everything.
    pub cancel: Option<&'static str>,
    /// The name of the next program that the person can bring to the front.
    pub show: Option<String>,
    /// The label of the button that goes on by force.
    pub anyway: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Area {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Area {
    fn covers(&self, other: &Self) -> bool {
        self.x < other.x + other.w
            && other.x < self.x + self.w
            && self.y < other.y + other.h
            && other.y < self.y + self.h
    }
}

/// The corner of `desk` for a panel of this size. The panel leaves `window` free, because the person
/// answers a question there. The usual corner is the one at the top right, also for a window that
/// leaves no corner free.
pub fn panel_corner(desk: Area, (w, h): (f32, f32), window: Option<Area>) -> (f32, f32) {
    let (right, bottom) = (desk.x + desk.w - w, desk.y + desk.h - h);
    let corners = [
        (right, desk.y),
        (desk.x, desk.y),
        (right, bottom),
        (desk.x, bottom),
    ];
    let is_free =
        |&(x, y): &(f32, f32)| window.is_none_or(|window| !window.covers(&Area { x, y, w, h }));
    corners.into_iter().find(is_free).unwrap_or(corners[0])
}

#[derive(Clone, Debug, Default)]
pub struct SessionEnd {
    run: Option<Run>,
    outcome: Outcome,
    // For the person at the computer, see `Self::take_message`.
    message: Option<String>,
}

impl SessionEnd {
    pub const fn new() -> Self {
        Self {
            run: None,
            outcome: Outcome::None,
            message: None,
        }
    }

    /// No program and no service may start while this is true.
    pub const fn is_active(&self) -> bool {
        self.run.is_some()
    }

    pub const fn outcome(&self) -> &Outcome {
        &self.outcome
    }

    /// Iterates over the names of the programs that still run without heap allocation.
    pub fn waiting_names(&self) -> impl Iterator<Item = &str> {
        self.run
            .as_ref()
            .map_or(&[][..], |run| run.members.as_slice())
            .iter()
            .map(|member| member.program.name.as_str())
    }

    /// Copies the names of the programs that still run into `out`, reusing existing `String`
    /// capacities when present.
    pub fn waiting_for_into(&self, out: &mut Vec<String>) {
        let Some(run) = &self.run else {
            out.clear();
            return;
        };
        let count = run.members.len();
        out.truncate(count);
        for (dst, member) in out.iter_mut().zip(run.members.iter()) {
            dst.clone_from(&member.program.name);
        }
        for member in &run.members[out.len()..] {
            out.push(member.program.name.clone());
        }
    }

    /// The names of the programs that still run.
    pub fn waiting_for(&self) -> Vec<String> {
        let mut out = Vec::new();
        self.waiting_for_into(&mut out);
        out
    }

    /// Tells the person one time why the computer goes on after a request without a person.
    pub fn take_message(&mut self) -> Option<String> {
        self.message.take()
    }

    /// A person used the computer at this time.
    pub fn used(&mut self, at: u64) {
        if let Some(run) = &mut self.run {
            run.moved = run.moved.max(at);
        }
    }

    /// The time until CranOS gives up. `None`: it waits without a limit, or it goes on in every case.
    pub fn gives_up_ns(&self, now: u64) -> Option<u64> {
        let run = self
            .run
            .as_ref()
            .filter(|run| run.origin == Origin::Remote && run.can_cancel())?;
        Some((run.moved + UNATTENDED_NS).saturating_sub(now))
    }

    /// Begins. A second click changes nothing. A person takes over a request without a person, so its
    /// time limit ends.
    pub fn request(&mut self, goal: Goal, origin: Origin, now: u64) -> Result<(), &'static str> {
        if let Some(run) = &mut self.run {
            let same = matches!(
                (run.goal, goal),
                (Goal::PowerOff, Goal::PowerOff)
                    | (Goal::Restart { .. }, Goal::Restart { .. })
                    | (Goal::Quit, Goal::Quit)
            );
            if !same {
                return Err(match run.goal {
                    Goal::Restart { .. } => "The computer already restarts. Cancel this first.",
                    Goal::PowerOff => "The computer already shuts down. Cancel this first.",
                    Goal::Quit => "The program already ends.",
                });
            }
            if origin == Origin::Person {
                run.origin = Origin::Person;
            }
            return Ok(());
        }
        self.outcome = Outcome::None;
        self.run = Some(Run {
            goal,
            origin,
            began: now,
            seen: now,
            moved: now,
            phase: Phase::Programs,
            members: Vec::new(),
            front: None,
            disks: Disks::InUse,
        });
        Ok(())
    }

    /// Keeps everything that still runs into `steps` without reallocating when `steps` has capacity.
    pub fn cancel_into(&mut self, steps: &mut Vec<Step>) {
        self.leave_into(Outcome::Cancelled, steps);
    }

    /// Keeps everything that still runs. A program that already saves and ends does not come back.
    pub fn cancel(&mut self) -> Vec<Step> {
        let mut steps = Vec::new();
        self.cancel_into(&mut steps);
        steps
    }

    fn leave_into(&mut self, outcome: Outcome, steps: &mut Vec<Step>) {
        steps.clear();
        let can = self.run.as_ref().is_some_and(Run::can_cancel);
        let Some(run) = self.run.take_if(|_| can) else {
            return;
        };
        self.outcome = outcome;
        steps.extend(
            run.members
                .iter()
                .filter(|member| member.stage == Stage::Asked)
                .map(|member| Step::GoOn(member.program.id)),
        );
    }

    /// The person accepts the loss for everything on the panel. A program that appears later gets a
    /// request first.
    pub fn anyway(&mut self, now: u64) {
        let Some(run) = &mut self.run else { return };
        if let Phase::Disks {
            anyway,
            drop_copies,
            ..
        } = &mut run.phase
        {
            let copies = matches!(run.disks, Disks::Held(_));
            *(if copies { drop_copies } else { anyway }) = true;
        }
        run.accept(now);
    }

    /// Returns the next program that waits for the person. The caller brings it to the front.
    pub fn show_next(&mut self) -> Option<u64> {
        let run = self.run.as_mut()?;
        run.front = Some(run.next_to_show()?.program.id);
        run.front
    }

    /// The program in front, while the person decides about it.
    pub fn front(&self) -> Option<u64> {
        self.run.as_ref()?.front()
    }

    /// Updates from borrowed [`ProgramRef`] slices and appends resulting steps into `steps` with
    /// zero steady-state heap allocations.
    pub fn update_refs_into(
        &mut self,
        now: u64,
        programs: &[ProgramRef<'_>],
        disks: &Disks,
        steps: &mut Vec<Step>,
    ) {
        steps.clear();
        let Some(run) = &mut self.run else { return };
        run.disks.assign_from(disks);
        run.take_refs(now, programs);
        let elapsed = now.saturating_sub(run.began);
        if run.goal == Goal::Quit
            && elapsed >= QUIT_NS
            && !run.members.is_empty()
            && run.members.iter().all(Member::is_undecided)
        {
            self.leave_into(Outcome::OutOfTime(Vec::new()), steps);
            return;
        }
        match run.origin {
            Origin::Remote
                if now.saturating_sub(run.moved) >= UNATTENDED_NS && run.can_cancel() =>
            {
                let open = run.open();
                self.message = Some(run.gave_up());
                self.leave_into(Outcome::OutOfTime(open), steps);
                return;
            }
            Origin::Watchdog if elapsed >= UNATTENDED_NS => {
                run.accept(now);
            }
            _ => {}
        }
        run.advance_into(
            now,
            run.origin == Origin::Watchdog && elapsed >= WATCHDOG_NS,
            steps,
        );
    }

    /// Takes borrowed [`Program`] slices and writes resulting steps into `steps`.
    pub fn update_into(
        &mut self,
        now: u64,
        programs: &[Program],
        disks: Disks,
        steps: &mut Vec<Step>,
    ) {
        steps.clear();
        let Some(run) = &mut self.run else { return };
        run.disks = disks;
        run.take_programs(now, programs);
        let elapsed = now.saturating_sub(run.began);
        if run.goal == Goal::Quit
            && elapsed >= QUIT_NS
            && !run.members.is_empty()
            && run.members.iter().all(Member::is_undecided)
        {
            self.leave_into(Outcome::OutOfTime(Vec::new()), steps);
            return;
        }
        match run.origin {
            Origin::Remote
                if now.saturating_sub(run.moved) >= UNATTENDED_NS && run.can_cancel() =>
            {
                let open = run.open();
                self.message = Some(run.gave_up());
                self.leave_into(Outcome::OutOfTime(open), steps);
                return;
            }
            Origin::Watchdog if elapsed >= UNATTENDED_NS => {
                run.accept(now);
            }
            _ => {}
        }
        run.advance_into(
            now,
            run.origin == Origin::Watchdog && elapsed >= WATCHDOG_NS,
            steps,
        );
    }

    /// Takes the programs that run now and the state of the disks. The caller carries out the steps in
    /// this order.
    pub fn update(&mut self, now: u64, programs: Vec<Program>, disks: Disks) -> Vec<Step> {
        let mut steps = Vec::new();
        self.update_into(now, &programs, disks, &mut steps);
        steps
    }

    /// Populates `slot` with the active panel view, reusing `title`, `lines`, and `show` string
    /// capacities across steady-state passes.
    pub fn view_into(&self, now: u64, slot: &mut Option<View>) {
        let Some(run) = &self.run else {
            *slot = None;
            return;
        };
        if run.goal == Goal::Quit {
            if !run.quit_view_into(now, slot) {
                *slot = None;
            }
            return;
        }
        let target = slot.get_or_insert_with(|| View {
            goal: run.goal,
            title: String::new(),
            lines: Vec::new(),
            cancel: None,
            show: None,
            anyway: None,
        });
        run.write_view_into(now, target);
    }

    /// Returns nothing while a program can still close by itself.
    pub fn view(&self, now: u64) -> Option<View> {
        let mut slot = None;
        self.view_into(now, &mut slot);
        slot
    }

    /// Formats the `GET /reboot` status JSON directly into `out` with zero intermediate heap
    /// allocations when `out` has capacity.
    pub fn write_status_json_into(&self, now: u64, out: &mut String) {
        out.clear();
        let outcome = match &self.outcome {
            Outcome::None => "none",
            Outcome::Cancelled => "cancelled",
            Outcome::OutOfTime(_) => "out_of_time",
        };
        out.push_str("{\"ok\":true,\"active\":");
        out.push_str(if self.is_active() { "true" } else { "false" });
        out.push_str(",\"outcome\":\"");
        out.push_str(outcome);
        out.push_str("\",\"waiting_for\":[");
        match &self.outcome {
            Outcome::None => {
                if let Some(run) = &self.run {
                    for (idx, member) in run.members.iter().enumerate() {
                        if idx > 0 {
                            out.push(',');
                        }
                        write_json_str_into(out, &member.program.name);
                    }
                }
            }
            Outcome::Cancelled => {}
            Outcome::OutOfTime(names) => {
                for (idx, name) in names.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_json_str_into(out, name);
                }
            }
        }
        out.push_str("],\"lines\":[");
        if let Some(run) = &self.run {
            run.write_view_json_lines_into(now, out);
        }
        out.push_str("],\"gives_up_in_s\":");
        match self.gives_up_ns(now) {
            Some(left) => push_u64_dec(out, left.div_ceil(SECOND)),
            None => out.push_str("null"),
        }
        out.push_str("}\n");
    }
}

impl Run {
    fn accept(&mut self, now: u64) {
        for member in self
            .members
            .iter_mut()
            .filter(|member| member.takes_consent(now))
        {
            member.consent = true;
        }
    }

    fn take_programs(&mut self, now: u64, programs: &[Program]) {
        self.take_iter(now, programs.len(), |i| ProgramRef::from(&programs[i]));
    }

    fn take_refs(&mut self, now: u64, programs: &[ProgramRef<'_>]) {
        self.take_iter(now, programs.len(), |i| programs[i]);
    }

    fn take_iter<'a>(&mut self, now: u64, len: usize, get: impl Fn(usize) -> ProgramRef<'a>) {
        let passed = now.saturating_sub(self.seen).min(PASS_NS);
        self.seen = now;
        let before = self.members.len();
        let mut seen_bits = [0u64; 4]; // Inline 256-slot bitset covers common desktops with 0 heap allocs.
        let mut overflow_seen = if len > 256 {
            alloc::vec![false; len]
        } else {
            Vec::new()
        };
        let mut closed = false;
        let mut write_idx = 0usize;
        for read_idx in 0..before {
            let id = self.members[read_idx].program.id;
            let mut matched = None;
            for j in 0..len {
                let prog = get(j);
                if prog.id == id {
                    matched = Some((j, prog));
                    break;
                }
            }
            if let Some((j, prog)) = matched {
                if j < 256 {
                    seen_bits[j >> 6] |= 1u64 << (j & 63);
                } else {
                    overflow_seen[j] = true;
                }
                let member = &mut self.members[read_idx];
                closed |= member.program.open && !prog.open;
                member.take_ref(now, passed, prog);
                if write_idx != read_idx {
                    self.members.swap(write_idx, read_idx);
                }
                write_idx += 1;
            } else {
                closed = true;
            }
        }
        if write_idx < before {
            self.members.truncate(write_idx);
        }
        for j in 0..len {
            let already = if j < 256 {
                (seen_bits[j >> 6] & (1u64 << (j & 63))) != 0
            } else {
                overflow_seen[j]
            };
            if !already {
                self.members.push(Member::new_from_ref(get(j)));
            }
        }
        if closed {
            self.moved = now;
        }
    }

    fn gave_up(&self) -> String {
        let what = if matches!(self.goal, Goal::PowerOff) {
            "shut down"
        } else {
            "restart"
        };
        let mut out = String::with_capacity(96);
        out.push_str("The computer did not ");
        out.push_str(what);
        out.push_str(". ");
        match (&self.phase, &self.disks) {
            (Phase::Disks { .. }, Disks::Failed(why)) => out.push_str(why),
            (Phase::Disks { .. }, Disks::Held(holds)) => {
                match holds.iter().find(|hold| !matches!(hold, Hold::Copy(_))) {
                    Some(hold) => hold.write_what(&mut out),
                    None => {
                        let open = self.open();
                        out.push_str("CranOS still saves ");
                        push_joined_names(&mut out, &open);
                        out.push('.');
                    }
                }
            }
            _ => {
                let open = self.open();
                push_joined_names(&mut out, &open);
                out.push_str(if open.len() > 1 {
                    " still run."
                } else {
                    " still runs."
                });
            }
        }
        out
    }

    fn next_to_show(&self) -> Option<&Member> {
        let front = self
            .members
            .iter()
            .position(|member| Some(member.program.id) == self.front);
        let (first, rest) = self.members.split_at(front.map_or(0, |at| at + 1));
        rest.iter().chain(first).find(|member| member.can_show())
    }

    fn front(&self) -> Option<u64> {
        self.members
            .iter()
            .find(|member| Some(member.program.id) == self.front && member.can_show())?;
        self.front
    }

    fn show(&mut self) -> Option<Step> {
        if self.front().is_some() {
            return None;
        }
        let next = self
            .members
            .iter()
            .find(|member| member.can_show() && member.waits_ns >= SHOW_NS)?;
        self.front = Some(next.program.id);
        self.front.map(Step::Show)
    }

    fn can_cancel(&self) -> bool {
        match self.phase {
            Phase::Programs => true,
            Phase::Disks { .. } => matches!(self.disks, Disks::Failed(_) | Disks::Held(_)),
            Phase::Finished => false,
        }
    }

    fn open(&self) -> Vec<String> {
        match (&self.phase, &self.disks) {
            (Phase::Disks { .. }, Disks::Failed(why)) => return alloc::vec![why.clone()],
            (Phase::Disks { .. }, Disks::Held(holds)) => {
                let mut out = Vec::with_capacity(holds.len());
                for hold in holds {
                    out.push(match hold {
                        Hold::Copy(name) => name.clone(),
                        _ => hold.what(),
                    });
                }
                return out;
            }
            _ => {}
        }
        let mut out = Vec::with_capacity(self.members.len());
        for member in &self.members {
            out.push(member.program.name.clone());
        }
        out
    }

    fn advance_into(&mut self, now: u64, last_moment: bool, steps: &mut Vec<Step>) {
        if matches!(self.phase, Phase::Finished) {
            return;
        }
        // Also a program that appears while the disks save has to end first.
        steps.extend(
            self.members
                .iter_mut()
                .filter_map(|member| member.advance(now)),
        );
        steps.extend(self.show());
        if !self.members.is_empty() && !last_moment {
            return;
        }
        if matches!(self.phase, Phase::Programs) {
            self.phase = Phase::Disks {
                since: now,
                anyway: false,
                drop_copies: false,
            };
            if self.disks == Disks::InUse {
                self.disks = Disks::Saving;
                steps.push(Step::Eject);
            }
        }
        if let Phase::Disks {
            since, drop_copies, ..
        } = &mut self.phase
        {
            let clicked = core::mem::take(drop_copies);
            if matches!(self.disks, Disks::Held(_)) {
                // The time of a slow disk starts after the copies.
                *since = now;
                steps.extend(clicked.then_some(Step::DropCopies));
            }
        }
        let anyway = matches!(self.phase, Phase::Disks { anyway: true, .. });
        if self.disks == Disks::Clean || anyway || last_moment {
            self.phase = Phase::Finished;
            steps.push(Step::Finish(self.goal));
        }
    }

    fn quit_view_into(&self, now: u64, slot: &mut Option<View>) -> bool {
        let Some(member) = self.members.first() else {
            return false;
        };
        let asks = member.program.way == Way::Request;
        let early = now.saturating_sub(self.began) < QUIET_NS;
        if early && (asks || !member.is_undecided()) {
            return false;
        }
        let target = slot.get_or_insert_with(|| View {
            goal: Goal::Quit,
            title: String::new(),
            lines: Vec::new(),
            cancel: None,
            show: None,
            anyway: None,
        });
        target.goal = Goal::Quit;
        target.title.clone_from(&member.program.name);
        set_single_line(&mut target.lines, member.quit_status(now));
        target.cancel = member.is_undecided().then_some("Cancel");
        if member.can_show() {
            match &mut target.show {
                Some(s) => s.clone_from(&member.program.name),
                None => target.show = Some(member.program.name.clone()),
            }
        } else {
            target.show = None;
        }
        target.anyway = member.takes_consent(now).then_some("Force Quit");
        true
    }

    fn write_view_into(&self, now: u64, view: &mut View) {
        let restart = matches!(self.goal, Goal::Restart { .. });
        let force = if restart {
            "Restart Anyway"
        } else {
            "Shut Down Anyway"
        };
        view.goal = self.goal;
        view.title.clear();
        view.title.push_str(if restart {
            "The computer restarts"
        } else {
            "The computer shuts down"
        });
        view.cancel = self.can_cancel().then_some("Cancel");
        match self.next_to_show() {
            Some(member) => match &mut view.show {
                Some(s) => s.clone_from(&member.program.name),
                None => view.show = Some(member.program.name.clone()),
            },
            None => view.show = None,
        }
        view.anyway = None;
        if !self.members.is_empty() {
            let count = self.members.len();
            view.lines.truncate(count);
            for (dst, member) in view.lines.iter_mut().zip(self.members.iter()) {
                member.write_view_line(now, dst);
            }
            for member in &self.members[view.lines.len()..] {
                let mut line = String::with_capacity(member.program.name.len() + 64);
                member.write_view_line(now, &mut line);
                view.lines.push(line);
            }
            view.anyway = self
                .members
                .iter()
                .any(|member| member.takes_consent(now))
                .then_some(force);
            return;
        }
        match (&self.phase, &self.disks) {
            (Phase::Disks { .. }, Disks::Failed(why)) => {
                set_single_line(&mut view.lines, why);
                view.anyway = Some(force);
            }
            (Phase::Disks { .. }, Disks::Held(holds)) => {
                let count = holds.len();
                view.lines.truncate(count);
                for (dst, hold) in view.lines.iter_mut().zip(holds.iter()) {
                    dst.clear();
                    hold.write_line(dst);
                }
                for hold in &holds[view.lines.len()..] {
                    let mut line = String::with_capacity(96);
                    hold.write_line(&mut line);
                    view.lines.push(line);
                }
                view.anyway = Some(force);
            }
            (Phase::Disks { since, .. }, Disks::Saving | Disks::InUse) => {
                let msg = if now.saturating_sub(*since) >= SLOW_DISK_NS {
                    "A disk is slow and still saves. Without it the last changes are lost."
                } else {
                    "The disks save."
                };
                set_single_line(&mut view.lines, msg);
                if now.saturating_sub(*since) >= SLOW_DISK_NS {
                    view.anyway = Some(force);
                }
            }
            _ => view.lines.clear(),
        }
    }

    fn write_view_json_lines_into(&self, now: u64, out: &mut String) {
        if self.goal == Goal::Quit {
            let Some(member) = self.members.first() else {
                return;
            };
            let asks = member.program.way == Way::Request;
            let early = now.saturating_sub(self.began) < QUIET_NS;
            if early && (asks || !member.is_undecided()) {
                return;
            }
            write_json_str_into(out, member.quit_status(now));
            return;
        }
        if !self.members.is_empty() {
            for (idx, member) in self.members.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push('"');
                write_json_escaped_chars(out, &member.program.name);
                out.push(' ');
                out.push_str(member.status(now));
                out.push_str(".\"");
            }
            return;
        }
        match (&self.phase, &self.disks) {
            (Phase::Disks { .. }, Disks::Failed(why)) => {
                write_json_str_into(out, why);
            }
            (Phase::Disks { .. }, Disks::Held(holds)) => {
                for (idx, hold) in holds.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    write_hold_json_line_into(hold, out);
                    out.push('"');
                }
            }
            (Phase::Disks { since, .. }, Disks::Saving | Disks::InUse) => {
                let msg = if now.saturating_sub(*since) >= SLOW_DISK_NS {
                    "A disk is slow and still saves. Without it the last changes are lost."
                } else {
                    "The disks save."
                };
                write_json_str_into(out, msg);
            }
            _ => {}
        }
    }
}

fn push_joined_names(out: &mut String, names: &[String]) {
    match names {
        [] => out.push_str("A program"),
        [one] => out.push_str(one),
        [one, other] => {
            out.push_str(one);
            out.push_str(" and ");
            out.push_str(other);
        }
        [one, rest @ ..] => {
            out.push_str(one);
            out.push_str(" and ");
            push_u64_dec(out, rest.len() as u64);
            out.push_str(" more programs");
        }
    }
}

fn set_single_line(lines: &mut Vec<String>, text: &str) {
    if let Some(first) = lines.first_mut() {
        first.clear();
        first.push_str(text);
        lines.truncate(1);
    } else {
        lines.push(String::from(text));
    }
}

fn write_hold_json_line_into(hold: &Hold, out: &mut String) {
    match hold {
        Hold::Copy(name) => {
            write_json_escaped_chars(out, name);
            out.push_str(" is being saved and comes back at the next start.");
        }
        Hold::List => {
            out.push_str(
                "CranOS saves the list of the closed programs. Without this a program that has quit can come back.",
            );
        }
        Hold::OldMemory => {
            out.push_str(
                "CranOS deletes old memory of closed programs from the disk. Without this a part of it stays there.",
            );
        }
        Hold::File => {
            out.push_str("CranOS makes room on the disk for the memory of closed programs.");
        }
        Hold::Prepared => {
            out.push_str("CranOS ends a program that it started in the background.");
        }
    }
}

fn write_json_str_into(out: &mut String, s: &str) {
    out.push('"');
    write_json_escaped_chars(out, s);
    out.push('"');
}

fn write_json_escaped_chars(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let code = c as usize;
                let esc = [b'\\', b'u', b'0', b'0', HEX[code >> 4], HEX[code & 0x0F]];
                if let Ok(s) = core::str::from_utf8(&esc) {
                    out.push_str(s);
                }
            }
            c => out.push(c),
        }
    }
}
