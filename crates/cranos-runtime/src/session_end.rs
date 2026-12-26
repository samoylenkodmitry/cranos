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

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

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
    Restart { entry: Option<u16> },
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
    fn what(&self) -> String {
        match self {
            Self::Copy(name) => format!("{name} is being saved and comes back at the next start."),
            Self::List => "CranOS saves the list of the closed programs.".into(),
            Self::OldMemory => "CranOS deletes old memory of closed programs from the disk.".into(),
            Self::File => "CranOS makes room on the disk for the memory of closed programs.".into(),
            Self::Prepared => "CranOS ends a program that it started in the background.".into(),
        }
    }

    /// The panel also says what a click on "Restart Anyway" leaves behind.
    fn line(&self) -> String {
        let rest = match self {
            Self::List => " Without this a program that has quit can come back.",
            Self::OldMemory => " Without this a part of it stays there.",
            Self::Copy(_) | Self::File | Self::Prepared => "",
        };
        self.what() + rest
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
    /// A silent guest has the order to write its files.
    Waking { since: u64 },
    /// The guest gets a copy of its memory and ends.
    Keeping { since: u64 },
    Saving { since: u64 },
    Ending { since: u64 },
    Stopped,
}

#[derive(Clone, Debug)]
struct Member {
    program: Program,
    stage: Stage,
    /// The person saw this name and clicked "Restart Anyway". The next step uses this up.
    consent: bool,
    /// The time without a sign of life, and without a window. See [`PASS_NS`].
    silent_ns: u64,
    closed_ns: u64,
    /// The time in which only the person can decide, and the picture at its begin.
    waits_ns: u64,
    seen: Option<u64>,
}

impl Member {
    fn new(program: Program) -> Self {
        let seen = program.picture;
        Self { program, stage: Stage::New, consent: false, silent_ns: 0, closed_ns: 0, waits_ns: 0, seen }
    }

    fn take(&mut self, now: u64, passed: u64, program: Program) {
        if program.alive_ns > self.program.alive_ns {
            self.silent_ns = 0;
        }
        self.silent_ns = (self.silent_ns + passed).min(now.saturating_sub(program.alive_ns));
        self.closed_ns = if program.open { 0 } else { self.closed_ns + passed };
        self.waits_ns += passed;
        self.program = program;
    }

    /// The program has closed, and nothing in its guest ends the guest.
    fn is_left_over(&self) -> bool {
        self.program.ignores_end && !self.program.open
    }

    /// The desktop can show this program to the person, who decides about it.
    fn can_show(&self) -> bool {
        self.is_undecided() && self.program.open && self.program.picture.is_some()
    }

    /// A program with a question draws it, also when it is slow.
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
            (Stage::Keeping { .. }, way) if way != (Way::Snapshot { kept: true }) && self.program.open => {
                self.stage = Stage::New;
                return None;
            }
            (Stage::Ending { .. } | Stage::Keeping { .. } | Stage::Saving { .. }, _) => return None,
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

    /// A step that began gets [`SLOW_SAVE_NS`], so a double click allows one step only.
    fn takes_consent(&self, now: u64) -> bool {
        match self.stage {
            Stage::New | Stage::Asked => !self.consent,
            Stage::Waking { since }
            | Stage::Ending { since }
            | Stage::Keeping { since }
            | Stage::Saving { since } => {
                !self.consent && now.saturating_sub(since) >= SLOW_SAVE_NS
            }
            Stage::Stopped => false,
        }
    }

    /// The person can still keep this program.
    fn is_undecided(&self) -> bool {
        !self.consent && matches!(self.stage, Stage::New | Stage::Asked)
    }

    /// The line about the only program. The title has its name.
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
}

#[derive(Clone, Debug)]
enum Phase {
    Programs,
    /// `drop_copies`: the click was about [`Disks::Held`]. The volumes still save.
    Disks { since: u64, anyway: bool, drop_copies: bool },
    Finished,
}

#[derive(Clone, Debug)]
struct Run {
    goal: Goal,
    origin: Origin,
    began: u64,
    /// The time of the last pass.
    seen: u64,
    /// The last time when something closed or a person used the computer.
    moved: u64,
    phase: Phase,
    members: Vec<Member>,
    /// The program that came to the front last.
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
    let corners = [(right, desk.y), (desk.x, desk.y), (right, bottom), (desk.x, bottom)];
    let is_free = |&(x, y): &(f32, f32)| window.is_none_or(|window| !window.covers(&Area { x, y, w, h }));
    corners.into_iter().find(is_free).unwrap_or(corners[0])
}

#[derive(Clone, Debug, Default)]
pub struct SessionEnd {
    run: Option<Run>,
    outcome: Outcome,
    /// For the person at the computer, see [`Self::take_message`].
    message: Option<String>,
}

impl SessionEnd {
    pub const fn new() -> Self {
        Self { run: None, outcome: Outcome::None, message: None }
    }

    /// No program and no service may start while this is true.
    pub const fn is_active(&self) -> bool {
        self.run.is_some()
    }

    pub const fn outcome(&self) -> &Outcome {
        &self.outcome
    }

    /// The names of the programs that still run.
    pub fn waiting_for(&self) -> Vec<String> {
        self.run.as_ref().map_or_else(Vec::new, |run| {
            run.members.iter().map(|member| member.program.name.clone()).collect()
        })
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
        let run = self.run.as_ref().filter(|run| run.origin == Origin::Remote && run.can_cancel())?;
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

    /// Keeps everything that still runs. A program that already saves and ends does not come back.
    pub fn cancel(&mut self) -> Vec<Step> {
        self.leave(Outcome::Cancelled)
    }

    fn leave(&mut self, outcome: Outcome) -> Vec<Step> {
        let can = self.run.as_ref().is_some_and(Run::can_cancel);
        let Some(run) = self.run.take_if(|_| can) else { return Vec::new() };
        self.outcome = outcome;
        run.members
            .iter()
            .filter(|member| member.stage == Stage::Asked)
            .map(|member| Step::GoOn(member.program.id))
            .collect()
    }

    /// The person accepts the loss for everything on the panel. A program that appears later gets a
    /// request first.
    pub fn anyway(&mut self, now: u64) {
        let Some(run) = &mut self.run else { return };
        if let Phase::Disks { anyway, drop_copies, .. } = &mut run.phase {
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

    /// Takes the programs that run now and the state of the disks. The caller carries out the steps in
    /// this order.
    pub fn update(&mut self, now: u64, programs: Vec<Program>, disks: Disks) -> Vec<Step> {
        let Some(run) = &mut self.run else { return Vec::new() };
        run.disks = disks;
        run.take(now, programs);
        let elapsed = now.saturating_sub(run.began);
        if run.goal == Goal::Quit
            && elapsed >= QUIT_NS
            && !run.members.is_empty()
            && run.members.iter().all(Member::is_undecided)
        {
            return self.leave(Outcome::OutOfTime(Vec::new()));
        }
        match run.origin {
            Origin::Remote if now.saturating_sub(run.moved) >= UNATTENDED_NS && run.can_cancel() => {
                let open = run.open();
                self.message = Some(run.gave_up());
                return self.leave(Outcome::OutOfTime(open));
            }
            Origin::Watchdog if elapsed >= UNATTENDED_NS => {
                run.accept(now);
            }
            _ => {}
        }
        run.advance(now, run.origin == Origin::Watchdog && elapsed >= WATCHDOG_NS)
    }

    /// Returns nothing while a program can still close by itself.
    pub fn view(&self, now: u64) -> Option<View> {
        let run = self.run.as_ref()?;
        if run.goal == Goal::Quit { run.quit_view(now) } else { Some(run.view(now)) }
    }
}

impl Run {
    fn accept(&mut self, now: u64) {
        for member in self.members.iter_mut().filter(|member| member.takes_consent(now)) {
            member.consent = true;
        }
    }

    fn take(&mut self, now: u64, programs: Vec<Program>) {
        let passed = now.saturating_sub(self.seen).min(PASS_NS);
        self.seen = now;
        let before = self.members.len();
        self.members.retain(|member| programs.iter().any(|program| program.id == member.program.id));
        let mut closed = self.members.len() < before;
        for program in programs {
            match self.members.iter_mut().find(|member| member.program.id == program.id) {
                Some(member) => {
                    closed |= member.program.open && !program.open;
                    member.take(now, passed, program);
                }
                None => self.members.push(Member::new(program)),
            }
        }
        if closed {
            self.moved = now;
        }
    }

    fn gave_up(&self) -> String {
        let what = if matches!(self.goal, Goal::PowerOff) { "shut down" } else { "restart" };
        let names = |names: &[String]| match names {
            [] => String::from("A program"),
            [one] => one.clone(),
            [one, other] => format!("{one} and {other}"),
            [one, rest @ ..] => format!("{one} and {} more programs", rest.len()),
        };
        let open = self.open();
        let why = match (&self.phase, &self.disks) {
            (Phase::Disks { .. }, Disks::Failed(why)) => why.clone(),
            (Phase::Disks { .. }, Disks::Held(holds)) => match holds.iter().find(|hold| !matches!(hold, Hold::Copy(_))) {
                Some(hold) => hold.what(),
                None => format!("CranOS still saves {}.", names(&open)),
            },
            _ => format!("{} still {}.", names(&open), if open.len() > 1 { "run" } else { "runs" }),
        };
        format!("The computer did not {what}. {why}")
    }

    /// The programs take turns. The last one that came to the front is the last one in the order.
    fn next_to_show(&self) -> Option<&Member> {
        let front = self.members.iter().position(|member| Some(member.program.id) == self.front);
        let (first, rest) = self.members.split_at(front.map_or(0, |at| at + 1));
        rest.iter().chain(first).find(|member| member.can_show())
    }

    fn front(&self) -> Option<u64> {
        self.members.iter().find(|member| Some(member.program.id) == self.front && member.can_show())?;
        self.front
    }

    /// One program at a time comes to the front without a click.
    fn show(&mut self) -> Option<Step> {
        if self.front().is_some() {
            return None;
        }
        let next = self.members.iter().find(|member| member.can_show() && member.waits_ns >= SHOW_NS)?;
        self.front = Some(next.program.id);
        self.front.map(Step::Show)
    }

    /// Volumes that are on their way out cannot come back.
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
                let name = |hold: &Hold| if let Hold::Copy(name) = hold { name.clone() } else { hold.what() };
                return holds.iter().map(name).collect();
            }
            _ => {}
        }
        self.members.iter().map(|member| member.program.name.clone()).collect()
    }

    fn advance(&mut self, now: u64, last_moment: bool) -> Vec<Step> {
        let mut steps = Vec::new();
        if matches!(self.phase, Phase::Finished) {
            return steps;
        }
        // Also a program that appears while the disks save has to end first.
        steps.extend(self.members.iter_mut().filter_map(|member| member.advance(now)));
        steps.extend(self.show());
        if !self.members.is_empty() && !last_moment {
            return steps;
        }
        if matches!(self.phase, Phase::Programs) {
            self.phase = Phase::Disks { since: now, anyway: false, drop_copies: false };
            if self.disks == Disks::InUse {
                self.disks = Disks::Saving;
                steps.push(Step::Eject);
            }
        }
        if let Phase::Disks { since, drop_copies, .. } = &mut self.phase {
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
        steps
    }

    fn quit_view(&self, now: u64) -> Option<View> {
        let member = self.members.first()?;
        let asks = member.program.way == Way::Request;
        let early = now.saturating_sub(self.began) < QUIET_NS;
        if early && (asks || !member.is_undecided()) {
            return None;
        }
        Some(View {
            goal: Goal::Quit,
            title: member.program.name.clone(),
            lines: alloc::vec![member.quit_status(now).into()],
            cancel: member.is_undecided().then_some("Cancel"),
            show: member.can_show().then(|| member.program.name.clone()),
            anyway: member.takes_consent(now).then_some("Force Quit"),
        })
    }

    fn view(&self, now: u64) -> View {
        let restart = matches!(self.goal, Goal::Restart { .. });
        let force = if restart { "Restart Anyway" } else { "Shut Down Anyway" };
        let mut view = View {
            goal: self.goal,
            title: if restart { "The computer restarts" } else { "The computer shuts down" }.into(),
            lines: Vec::new(),
            cancel: self.can_cancel().then_some("Cancel"),
            show: self.next_to_show().map(|member| member.program.name.clone()),
            anyway: None,
        };
        if !self.members.is_empty() {
            view.lines = self
                .members
                .iter()
                .map(|member| format!("{} {}.", member.program.name, member.status(now)))
                .collect();
            view.anyway = self.members.iter().any(|member| member.takes_consent(now)).then_some(force);
            return view;
        }
        match (&self.phase, &self.disks) {
            (Phase::Disks { .. }, Disks::Failed(why)) => {
                view.lines.push(why.clone());
                view.anyway = Some(force);
            }
            (Phase::Disks { .. }, Disks::Held(holds)) => {
                view.lines.extend(holds.iter().map(Hold::line));
                view.anyway = Some(force);
            }
            (Phase::Disks { since, .. }, Disks::Saving | Disks::InUse) => {
                if now.saturating_sub(*since) >= SLOW_DISK_NS {
                    view.lines.push("A disk is slow and still saves. Without it the last changes are lost.".into());
                    view.anyway = Some(force);
                } else {
                    view.lines.push("The disks save.".into());
                }
            }
            _ => {}
        }
        view
    }
}
