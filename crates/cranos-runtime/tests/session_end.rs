use cranos_runtime::session_end::*;

const S: u64 = 1_000_000_000;
const RESTART: Goal = Goal::Restart { entry: None };
const ASKS: Way = Way::Request;

/// A desktop with programs. Time and answers come from the test.
struct Desk {
    end: SessionEnd,
    now: u64,
    programs: Vec<Program>,
    disks: Disks,
}

impl Desk {
    fn new(programs: &[(u64, &str, Way)]) -> Self {
        let mut desk = Self { end: SessionEnd::new(), now: 100 * S, programs: Vec::new(), disks: Disks::InUse };
        for (id, name, way) in programs {
            desk.start(*id, name, *way);
        }
        desk
    }

    fn start(&mut self, id: u64, name: &str, way: Way) {
        let (name, alive_ns) = (name.into(), self.now);
        self.programs.push(Program {
            id,
            name,
            way,
            alive_ns,
            open: true,
            windows: Vec::new(),
            returns: false,
            hangs: false,
            ignores_end: false,
            picture: None,
        });
    }

    fn program(&mut self, id: u64) -> &mut Program {
        self.programs.iter_mut().find(|p| p.id == id).unwrap()
    }

    fn ends(&mut self, id: u64) {
        self.programs.retain(|p| p.id != id);
    }

    fn begin(&mut self, goal: Goal, origin: Origin) -> Vec<Step> {
        self.end.request(goal, origin, self.now).unwrap();
        self.pass()
    }

    fn pass(&mut self) -> Vec<Step> {
        let steps = self.end.update(self.now, self.programs.clone(), self.disks.clone());
        if steps.contains(&Step::Eject) {
            self.disks = Disks::Saving;
        }
        steps
    }

    /// The time goes on in short passes. All guests answer, except the silent one.
    fn wait(&mut self, seconds: u64, silent: u64) -> Vec<Step> {
        let mut steps = Vec::new();
        for _ in 0..seconds * S / PASS_NS {
            self.now += PASS_NS;
            for program in self.programs.iter_mut().filter(|p| p.id != silent) {
                program.alive_ns = self.now;
            }
            steps.extend(self.pass());
        }
        steps
    }

    /// The desktop stands still and asks no guest. Then it makes one pass.
    fn stand_still(&mut self, seconds: u64) -> Vec<Step> {
        self.now += seconds * S;
        self.pass()
    }

    fn view(&self) -> View {
        self.end.view(self.now).expect("a panel")
    }
}

#[test]
fn an_empty_desktop_restarts_in_the_first_pass() {
    let mut desk = Desk::new(&[]);
    desk.disks = Disks::Clean;
    assert_eq!(desk.begin(RESTART, Origin::Remote), [Step::Finish(RESTART)]);
    assert_eq!(desk.wait(5, 0), []);
}

#[test]
fn programs_end_first_and_disks_save_last() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS), (2, "Browser", ASKS)]);
    assert_eq!(desk.begin(Goal::PowerOff, Origin::Person), [Step::Ask(1), Step::Ask(2)]);
    desk.ends(2);
    assert_eq!(desk.wait(3, 0), []);
    assert_eq!(desk.end.waiting_for(), ["Editor"]);
    desk.ends(1);
    assert_eq!(desk.wait(1, 0), [Step::Eject]);
    assert_eq!(desk.wait(5, 0), []);
    desk.disks = Disks::Clean;
    assert_eq!(desk.wait(1, 0), [Step::Finish(Goal::PowerOff)]);
}

#[test]
fn a_program_that_refuses_waits_for_the_person() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    assert_eq!(desk.wait(3600, 0), [], "no time limit may end the program");
    let view = desk.view();
    assert!(view.lines[0].contains("Editor") && view.cancel, "{view:?}");
    assert_eq!(view.anyway, Some("Restart Anyway"));

    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::End(1)], "it still gets time to save");
    assert_eq!(desk.view().anyway, None);
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [], "a double click allows one step only");
    desk.ends(1);
    assert_eq!(desk.wait(1, 0), [Step::Eject]);
}

#[test]
fn a_program_that_writes_for_long_ends_only_with_a_click() {
    let mut desk = Desk::new(&[(1, "Browser", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::End(1)]);
    // Its display has ended, so the guest gives no sign of life while it writes to a slow disk.
    assert_eq!(desk.wait(600, 1), []);
    let view = desk.view();
    assert_eq!(view.lines, ["Browser still saves its files. Without this its last changes are lost."]);
    assert_eq!(view.anyway, Some("Restart Anyway"));
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(9, 1), [Step::Write(1)], "its files go to the disk without the program");
    assert_eq!(desk.view().anyway, None);
    assert_eq!(desk.wait(600, 1), []);
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(600, 1), [Step::Stop(1)]);
}

#[test]
fn a_guest_with_an_older_bridge_ends_after_its_last_window() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(Goal::Quit, Origin::Person);
    desk.program(1).open = false;
    assert_eq!(desk.wait(2, 0), [Step::End(1)]);
    assert_eq!(desk.wait(10, 0), [], "a program can need time after its window is gone");
    // The bridge has seen the order and goes on.
    desk.program(1).ignores_end = true;
    assert_eq!(desk.wait(1, 0), [Step::Write(1)]);
    assert_eq!(desk.wait(28, 0), []);
    assert_eq!(desk.wait(2, 0), [Step::Stop(1)], "nothing in the guest took the order to write");

    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(Goal::Quit, Origin::Person);
    desk.program(1).ignores_end = true;
    assert_eq!(desk.wait(50, 0), [], "it can have a question in its window");
}

#[test]
fn a_guest_without_a_window_ends_without_a_click() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    // One window closes and the next one opens in the same second.
    desk.program(1).open = false;
    desk.now += S / 2;
    assert_eq!(desk.pass(), []);
    // The guest cannot open the next one while the desktop stands still.
    assert_eq!(desk.stand_still(15), []);
    desk.program(1).open = true;
    assert_eq!(desk.wait(60, 0), []);
    desk.program(1).open = false;
    assert_eq!(desk.wait(1, 0), [Step::End(1)]);
    // Its program still works. Without a click no force ends it.
    assert_eq!(desk.wait(300, 0), []);
    assert_eq!(desk.view().anyway, Some("Restart Anyway"));
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::Write(1)]);
}

#[test]
fn a_program_that_still_starts_is_asked_when_it_can_answer() {
    let mut desk = Desk::new(&[(1, "Editor", Way::Nothing)]);
    assert_eq!(desk.begin(RESTART, Origin::Person), []);
    desk.program(1).way = ASKS;
    assert_eq!(desk.wait(1, 0), [Step::Ask(1)]);
}

#[test]
fn a_program_whose_first_window_comes_after_the_request_is_asked_again() {
    let mut desk = quit(ASKS);
    desk.program(1).open = false;
    assert_eq!(desk.begin(Goal::Quit, Origin::Person), [Step::Ask(1)]);
    // A first question, then the window behind it.
    for window in [1, 2] {
        (desk.program(1).open, desk.program(1).windows) = (true, vec![window]);
        assert_eq!(desk.pass(), [Step::Ask(1)]);
        assert_eq!(desk.wait(2, 0), [], "one request is enough");
    }
    (desk.program(1).open, desk.program(1).windows) = (false, vec![]);
    assert_eq!(desk.wait(2, 0), [Step::End(1)]);
}

#[test]
fn a_question_of_a_program_that_hides_its_window_stays() {
    let mut desk = quit(ASKS);
    let (window, question) = (vec![1], vec![2]);
    desk.program(1).windows = window.clone();
    assert_eq!(desk.begin(Goal::Quit, Origin::Person), [Step::Ask(1)]);
    // A request to the question means "Cancel" there, so the window comes back.
    for (windows, step) in [(&question, true), (&window, true), (&question, false)] {
        desk.program(1).windows.clone_from(windows);
        assert_eq!(desk.wait(2, 0), if step { vec![Step::Ask(1)] } else { vec![] });
    }
}

#[test]
fn the_windows_behind_a_question_get_a_second_request() {
    let mut desk = quit(ASKS);
    // The question 2 was there before the request.
    desk.program(1).windows = vec![1, 2];
    assert_eq!(desk.begin(Goal::Quit, Origin::Person), [Step::Ask(1)]);
    assert_eq!(desk.wait(3, 0), []);
    desk.program(1).windows = vec![1];
    assert_eq!(desk.wait(2, 0), [Step::Ask(1)]);
    assert_eq!(desk.wait(9, 0), [], "one more request is enough");
}

#[test]
fn an_answer_to_the_request_stays_open() {
    let mut desk = quit(ASKS);
    desk.program(1).windows = vec![1, 2];
    assert_eq!(desk.begin(Goal::Quit, Origin::Person), [Step::Ask(1)]);
    // Window 2 closes. Window 1 shows the question 3 a moment later.
    desk.program(1).windows = vec![1];
    assert_eq!(desk.pass(), []);
    desk.program(1).windows = vec![1, 3];
    assert_eq!(desk.wait(9, 0), []);
    // The person clicks "Cancel" there. The question must not come again.
    desk.program(1).windows = vec![1];
    assert_eq!(desk.wait(9, 0), []);
}

#[test]
fn cancel_keeps_what_still_runs() {
    let entry = Goal::Restart { entry: Some(3) };
    let mut desk = Desk::new(&[(1, "Editor", ASKS), (2, "Browser", ASKS)]);
    desk.begin(entry, Origin::Person);
    desk.ends(2);
    desk.wait(1, 0);
    assert_eq!(desk.end.cancel(), [Step::GoOn(1)]);
    assert!(!desk.end.is_active() && desk.end.view(desk.now).is_none());
    assert_eq!(desk.end.outcome(), &Outcome::Cancelled);
    assert_eq!(desk.wait(100, 0), []);
    assert_eq!(desk.end.cancel(), []);

    // The next restart asks again and does not know the old boot entry.
    assert_eq!(desk.begin(RESTART, Origin::Person), [Step::Ask(1)]);
    desk.ends(1);
    desk.disks = Disks::Clean;
    assert_eq!(desk.wait(1, 0), [Step::Finish(RESTART)]);
}

#[test]
fn the_boot_entry_survives_the_wait() {
    let entry = Goal::Restart { entry: Some(3) };
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(entry, Origin::Remote);
    // A click on Restart takes the request over. It has no entry of its own.
    desk.end.request(RESTART, Origin::Person, desk.now).unwrap();
    assert_eq!(desk.wait(300, 0), [], "the person removed the time limit");
    desk.ends(1);
    desk.disks = Disks::Clean;
    assert_eq!(desk.wait(1, 0), [Step::Finish(entry)]);
}

#[test]
fn two_clicks_ask_once() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    assert_eq!(desk.begin(RESTART, Origin::Person), [Step::Ask(1)]);
    assert_eq!(desk.begin(RESTART, Origin::Person), []);
    assert!(desk.end.request(Goal::PowerOff, Origin::Person, desk.now).is_err());
    assert_eq!(desk.view().anyway, Some("Restart Anyway"));
}

#[test]
fn a_silent_guest_is_named_and_can_write_before_it_stops() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS), (2, "Browser", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    assert_eq!(desk.wait(11, 1), []);
    let view = desk.view();
    assert!(view.lines[0].contains("Editor does not answer"), "{view:?}");
    assert!(!view.lines[1].contains("does not answer"), "{view:?}");
    assert_eq!(desk.wait(18, 1), []);
    assert_eq!(desk.wait(2, 1), [Step::Write(1)], "it can have changes in memory");
    assert!(desk.view().lines[0].contains("Editor does not answer. It gets time to write"));
    assert_eq!(desk.wait(28, 1), []);
    assert_eq!(desk.wait(2, 1), [Step::Stop(1)], "the other program stays");
}

#[test]
fn a_silent_guest_that_wakes_up_ends_only_with_a_click() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    // Its image is on a slow disk.
    assert_eq!(desk.wait(31, 1), [Step::Write(1)]);
    // It takes the order and gives no other sign of life while it writes.
    assert_eq!(desk.wait(1, 0), []);
    assert_eq!(desk.wait(600, 1), []);
    assert!(desk.view().lines[0].contains("still saves its files"));
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 1), [Step::Stop(1)]);
}

#[test]
fn a_desktop_that_stood_still_ends_no_guest() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    for _ in 0..8 {
        assert_eq!(desk.stand_still(15), []);
    }
    assert!(desk.view().lines[0].contains("has not closed yet"), "{:?}", desk.view());
    // The guest answers in the first pass after the long one.
    assert_eq!(desk.wait(60, 0), []);

    // The same for a guest that already has the order to write.
    assert_eq!(desk.wait(31, 1), [Step::Write(1)]);
    for _ in 0..8 {
        assert_eq!(desk.stand_still(15), []);
    }
}

#[test]
fn consent_lets_a_silent_guest_write_and_the_next_one_stops_it() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    desk.wait(11, 1);
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 1), [Step::Write(1)]);
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(10, 1), [], "a double click allows one step only");
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 1), [Step::Stop(1)]);
}

#[test]
fn a_remote_request_does_not_wait_for_a_dead_guest() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(RESTART, Origin::Remote);
    assert_eq!(desk.wait(61, 1), [Step::Write(1), Step::Stop(1)]);
    desk.ends(1);
    assert_eq!(desk.wait(1, 1), [Step::Eject]);
    desk.disks = Disks::Clean;
    assert_eq!(desk.wait(30, 1), [Step::Finish(RESTART)]);
}

#[test]
fn a_guest_that_answers_again_stays() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    desk.wait(25, 1);
    assert_eq!(desk.wait(100, 0), []);
    assert!(desk.view().lines[0].contains("has not closed yet"));
}

#[test]
fn a_program_that_starts_late_is_asked_and_has_no_consent() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::End(1)]);
    desk.start(2, "Browser", ASKS);
    assert_eq!(desk.wait(1, 0), [Step::Ask(2)]);
    desk.ends(1);
    assert_eq!(desk.wait(100, 0), []);
    assert_eq!(desk.view().anyway, Some("Restart Anyway"));
}

#[test]
fn another_run_of_a_program_is_another_program() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    desk.ends(1);
    desk.start(7, "Editor", ASKS);
    assert_eq!(desk.wait(1, 0), [Step::Ask(7)]);
}

#[test]
fn a_program_that_comes_back_needs_no_click() {
    let mut desk = Desk::new(&[(1, "Old", Way::Snapshot { kept: true })]);
    assert_eq!(desk.begin(RESTART, Origin::Person), [Step::Save(1)]);
    assert!(desk.view().lines[0].contains("comes back at the next start"));
    // Its files go to a slow disk. No force ends it without a click.
    assert_eq!(desk.wait(300, 0), []);
    assert!(desk.view().lines[0].contains("still saves its files"));
    assert_eq!(desk.view().anyway, Some("Restart Anyway"));
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::Stop(1)]);
}

#[test]
fn a_program_that_cannot_be_kept_after_all_runs_on() {
    let mut desk = Desk::new(&[(1, "Old", Way::Snapshot { kept: true })]);
    assert_eq!(desk.begin(RESTART, Origin::Person), [Step::Save(1)]);
    // The storage service cannot watch its folder, so a copy has no use.
    desk.program(1).way = Way::Snapshot { kept: false };
    assert_eq!(desk.wait(100, 0), []);
    let view = desk.view();
    assert!(view.lines[0].contains("cannot ask it to save its work") && view.cancel, "{view:?}");
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::Write(1)]);
}

#[test]
fn a_program_that_shows_its_first_window_after_the_request_is_saved() {
    let mut desk = Desk::new(&[(1, "Old", ASKS)]);
    desk.program(1).open = false;
    assert_eq!(desk.begin(RESTART, Origin::Person), [Step::Ask(1)]);
    desk.program(1).open = true;
    desk.program(1).way = Way::Snapshot { kept: true };
    assert_eq!(desk.wait(1, 0), [Step::Save(1)]);
}

#[test]
fn a_program_that_does_not_come_back_needs_a_click_and_saves_its_files() {
    let mut desk = Desk::new(&[(1, "Old", Way::Snapshot { kept: false })]);
    assert_eq!(desk.begin(RESTART, Origin::Person), []);
    assert_eq!(desk.wait(100, 0), []);
    assert!(desk.view().lines[0].contains("cannot ask it to save its work"));
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::Write(1)]);
    assert!(desk.view().lines[0].contains("saves its files"));
    // The click was no consent to lose the files of a slow disk.
    assert_eq!(desk.wait(300, 0), []);
    assert!(desk.view().lines[0].contains("still saves its files"));
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::Stop(1)]);
}

#[test]
fn a_program_without_any_way_waits_for_the_click() {
    let mut desk = Desk::new(&[(1, "Install", Way::Nothing)]);
    assert_eq!(desk.begin(RESTART, Origin::Person), []);
    assert_eq!(desk.wait(100, 0), []);
    assert!(desk.view().lines[0].contains("cannot ask it to end"));
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::Stop(1)]);
}

#[test]
fn a_remote_request_stops_and_names_the_program() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS), (2, "Browser", ASKS)]);
    desk.begin(Goal::Restart { entry: Some(3) }, Origin::Remote);
    desk.ends(2);
    assert_eq!(desk.wait(UNATTENDED_NS / S - 1, 0), []);
    assert_eq!(desk.wait(1, 0), [Step::GoOn(1)]);
    assert!(!desk.end.is_active());
    assert_eq!(desk.end.outcome(), &Outcome::OutOfTime(vec!["Editor".into()]));
    let text = "The computer did not restart, because Editor was open.";
    assert_eq!((desk.end.take_notice(), desk.end.take_notice()), (Some(text.into()), None));
    // A new request forgets the old result.
    desk.begin(RESTART, Origin::Remote);
    assert_eq!(desk.end.outcome(), &Outcome::None);
}

#[test]
fn the_watchdog_restarts_in_every_case() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS), (2, "Install", Way::Nothing)]);
    desk.begin(RESTART, Origin::Watchdog);
    assert_eq!(desk.wait(UNATTENDED_NS / S - 1, 0), []);
    assert_eq!(desk.wait(1, 0), [Step::End(1), Step::Stop(2)]);
    let steps = desk.wait((WATCHDOG_NS - UNATTENDED_NS) / S, 0);
    let forced = [Step::Write(1), Step::Stop(1), Step::Eject, Step::Finish(RESTART)];
    assert_eq!(steps, forced, "also when nothing ends");
}

#[test]
fn a_slow_disk_is_shown_and_needs_a_click() {
    let mut desk = Desk::new(&[]);
    assert_eq!(desk.begin(RESTART, Origin::Person), [Step::Eject]);
    let view = desk.view();
    assert_eq!((view.cancel, view.anyway), (false, None), "{view:?}");
    assert_eq!(desk.wait(600, 0), []);
    let view = desk.view();
    assert!(view.lines[0].contains("slow"), "{view:?}");
    assert_eq!((view.cancel, view.anyway), (false, Some("Restart Anyway")));
    assert_eq!(desk.end.cancel(), [], "the volumes are on their way out");
    assert!(desk.end.is_active());
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(2, 0), [Step::Finish(RESTART)]);
}

#[test]
fn the_memory_of_a_closed_program_goes_to_the_disk_before_the_volumes_save() {
    let mut desk = Desk::new(&[]);
    assert_eq!(desk.begin(RESTART, Origin::Person), [Step::Eject]);
    desk.disks = Disks::Copying(vec!["Browser".into()]);
    assert_eq!(desk.wait(600, 0), [], "no time limit may cut the copy off");
    let view = desk.view();
    assert_eq!(view.lines, ["Browser is being saved and comes back at the next start."]);
    assert_eq!((view.cancel, view.anyway), (true, Some("Restart Anyway")));

    // The click drops the copy only.
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::DropCopies]);
    // An older copy of the program leaves the disk too. A dead disk must not hold the restart.
    desk.disks = Disks::Copying(Vec::new());
    assert_eq!(desk.wait(1, 0), []);
    let view = desk.view();
    assert_eq!((view.lines, view.anyway), (vec!["The disks save.".to_string()], Some("Restart Anyway")));
    // The same when the copy ends in the moment of the click.
    desk.end.anyway(desk.now);
    desk.disks = Disks::Saving;
    assert_eq!(desk.wait(29, 0), []);
    assert_eq!(desk.view().anyway, None);
    desk.disks = Disks::Clean;
    assert_eq!(desk.wait(1, 0), [Step::Finish(RESTART)]);
}

#[test]
fn consent_for_a_program_is_no_consent_for_a_disk() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    desk.end.anyway(desk.now);
    desk.wait(1, 0);
    desk.ends(1);
    assert_eq!(desk.wait(1, 0), [Step::Eject]);
    desk.disks = Disks::Failed("The volume Data did not save every change.".into());
    assert_eq!(desk.wait(100, 0), []);
    let view = desk.view();
    assert_eq!(view.lines, ["The volume Data did not save every change."]);
    assert_eq!((view.cancel, view.anyway), (true, Some("Restart Anyway")));
    assert_eq!(desk.end.cancel(), []);
    assert!(!desk.end.is_active());
}

#[test]
fn a_person_at_the_computer_starts_the_time_limit_again() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS), (2, "Browser", ASKS), (3, "Mail", ASKS)]);
    desk.begin(Goal::PowerOff, Origin::Remote);
    desk.wait(60, 0);
    assert_eq!(desk.end.time_left_ns(desk.now), Some(UNATTENDED_NS - 60 * S));
    desk.end.attended(desk.now);
    assert_eq!(desk.wait(UNATTENDED_NS / S - 1, 0), []);
    assert_eq!(desk.wait(1, 0).len(), 3);
    let text = "The computer did not shut down, because Editor, Browser and Mail were open.";
    assert_eq!(desk.end.take_notice().as_deref(), Some(text));
    assert_eq!(desk.end.time_left_ns(desk.now), None);
}

#[test]
fn a_window_that_closes_late_starts_the_time_limit_again() {
    let mut desk = Desk::new(&[(1, "Editor", ASKS)]);
    desk.program(1).windows = vec![1];
    desk.begin(RESTART, Origin::Remote);
    desk.wait(UNATTENDED_NS / S - 1, 0);
    (desk.program(1).open, desk.program(1).windows) = (false, vec![]);
    assert_eq!(desk.wait(3, 0), [Step::End(1)]);
    desk.ends(1);
    assert_eq!(desk.pass(), [Step::Eject]);
}

#[test]
fn a_remote_request_reports_a_failed_disk() {
    let mut desk = Desk::new(&[]);
    desk.begin(RESTART, Origin::Remote);
    desk.disks = Disks::Failed("The volume Data did not save every change.".into());
    assert_eq!(desk.wait(UNATTENDED_NS / S, 0), []);
    assert_eq!(
        desk.end.outcome(),
        &Outcome::OutOfTime(vec!["The volume Data did not save every change.".into()])
    );
    let text = "The computer did not restart. The volume Data did not save every change.";
    assert_eq!(desk.end.take_notice().as_deref(), Some(text));
}

/// One program that a person quits.
fn quit(way: Way) -> Desk {
    let mut desk = Desk::new(&[(1, "Notes", way)]);
    desk.disks = Disks::Clean;
    desk
}

#[test]
fn a_program_quits_without_a_panel() {
    let mut desk = quit(ASKS);
    assert_eq!(desk.begin(Goal::Quit, Origin::Person), [Step::Ask(1)]);
    assert_eq!(desk.end.view(desk.now), None);
    desk.program(1).open = false;
    assert_eq!(desk.wait(2, 0), [Step::End(1)]);
    assert_eq!(desk.end.view(desk.now), None);
    desk.ends(1);
    assert_eq!(desk.wait(1, 0), [Step::Finish(Goal::Quit)]);
}

#[test]
fn a_program_with_a_question_gets_time_for_the_answer() {
    let mut desk = quit(ASKS);
    desk.begin(Goal::Quit, Origin::Person);
    assert_eq!(desk.wait(8, 0), []);
    let view = desk.view();
    assert_eq!((view.title.as_str(), view.cancel, view.anyway), ("Notes", true, Some("Force Quit")));
    assert!(view.lines[0].contains("your answer in its window"));
    // The person answered "Cancel" in the window. No force and no new request follows.
    assert_eq!(desk.wait(100, 0), [Step::GoOn(1)]);
    assert!(!desk.end.is_active());
    assert_eq!(desk.begin(Goal::Quit, Origin::Person), [Step::Ask(1)]);
}

#[test]
fn force_quit_needs_a_click() {
    let mut desk = quit(ASKS);
    desk.begin(Goal::Quit, Origin::Person);
    desk.wait(8, 0);
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::End(1)]);
    assert_eq!((desk.view().cancel, desk.view().anyway), (false, None));
    // The guest gets its time to save, also when it needs longer than the wish to quit lives.
    assert_eq!(desk.wait(100, 0), []);
    assert_eq!(desk.view().anyway, Some("Force Quit"));
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::Write(1)]);

    let mut hangs = quit(ASKS);
    hangs.begin(Goal::Quit, Origin::Person);
    hangs.wait(10, 1);
    assert!(hangs.view().lines[0].contains("does not answer"));
    hangs.end.anyway(hangs.now);
    assert_eq!(hangs.wait(1, 1), [Step::Write(1)]);
    assert!(hangs.view().lines[0].contains("time to write its files"));
    // It stays silent. The first click was enough.
    assert_eq!(hangs.wait(30, 1), [Step::Stop(1)]);
}

#[test]
fn a_program_that_takes_no_request_needs_the_person_at_once() {
    let mut desk = quit(Way::Snapshot { kept: false });
    assert_eq!(desk.begin(Goal::Quit, Origin::Person), []);
    assert!(desk.view().lines[0].contains("loses the unsaved work"));
    assert!(desk.end.cancel().is_empty() && !desk.end.is_active());
    desk.begin(Goal::Quit, Origin::Person);
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::Write(1)]);
    assert_eq!(desk.end.view(desk.now), None);
}

#[test]
fn a_guest_that_still_saves_is_not_forgotten() {
    let mut desk = quit(ASKS);
    desk.begin(Goal::Quit, Origin::Person);
    desk.program(1).open = false;
    assert_eq!(desk.wait(100, 0), [Step::End(1)]);
    assert!(desk.end.is_active());
    assert_eq!(desk.view().anyway, Some("Force Quit"));
}

/// Each program has a window that the desktop can show.
fn with_windows(programs: &[(u64, &str, Way)]) -> Desk {
    let mut desk = Desk::new(programs);
    desk.programs.iter_mut().for_each(|program| program.picture = Some(1));
    desk
}

#[test]
fn programs_that_stay_open_come_to_the_front_one_by_one() {
    let mut desk = with_windows(&[(1, "Editor", ASKS), (2, "Browser", ASKS), (3, "Mail", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    assert_eq!(desk.wait(2, 0), []);
    desk.ends(1);
    assert_eq!(desk.wait(2, 0), [Step::Show(2)], "a program that closes at once stays where it is");
    assert_eq!(desk.wait(20, 0), [], "the person can bring another window to the front");
    desk.ends(2);
    assert_eq!(desk.wait(1, 0), [Step::Show(3)]);
    assert_eq!(desk.end.cancel(), [Step::GoOn(3)]);
}

#[test]
fn the_button_shows_the_next_program() {
    let mut desk = with_windows(&[(1, "Editor", ASKS), (2, "Browser", ASKS), (3, "Install", Way::Nothing)]);
    desk.program(3).picture = None;
    desk.begin(RESTART, Origin::Person);
    assert_eq!(desk.wait(4, 0), [Step::Show(1)]);
    assert_eq!(desk.view().show.as_deref(), Some("Browser"));
    assert_eq!(desk.end.show_next(), Some(2));
    assert_eq!(desk.wait(4, 0), []);
    assert_eq!(desk.view().show.as_deref(), Some("Editor"));
    assert_eq!(desk.end.show_next(), Some(1));
    desk.ends(2);
    desk.wait(1, 0);
    assert_eq!(desk.end.show_next(), Some(1), "the only one that is left");
    desk.end.anyway(desk.now);
    desk.wait(1, 0);
    assert_eq!((desk.end.show_next(), desk.view().show), (None, None), "it saves its work");
}

#[test]
fn a_program_that_draws_nothing_after_its_request_does_not_answer() {
    let mut desk = with_windows(&[(1, "Editor", ASKS), (2, "Browser", ASKS)]);
    desk.begin(RESTART, Origin::Person);
    desk.wait(5, 0);
    desk.program(2).picture = Some(2);
    desk.wait(4, 0);
    assert!(desk.view().lines.iter().all(|line| line.contains("has not closed yet")));
    desk.wait(2, 0);
    let view = desk.view();
    assert!(view.lines[0].contains("Editor does not answer"), "{view:?}");
    assert!(view.lines[1].contains("Browser has not closed yet"), "{view:?}");
    // It was only slow.
    desk.program(1).picture = Some(2);
    desk.wait(1, 0);
    assert!(desk.view().lines[0].contains("Editor has not closed yet"));
    assert_eq!(desk.view().anyway, Some("Restart Anyway"));
}

#[test]
fn a_program_that_takes_only_the_signal_waits_for_the_person() {
    let mut desk = with_windows(&[(1, "Browser", Way::Signal)]);
    assert_eq!(desk.begin(RESTART, Origin::Person), [], "the log must not say that CranOS asked it");
    assert_eq!(desk.wait(100, 0), [Step::Show(1)]);
    assert!(desk.view().lines[0].contains("cannot ask it to save its work"));
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::End(1)]);

    let mut desk = quit(Way::Signal);
    desk.begin(Goal::Quit, Origin::Person);
    assert!(desk.view().lines[0].contains("loses the unsaved work"), "at once");
}

#[test]
fn the_panel_leaves_the_window_with_the_question_free() {
    let desk = Area { x: 12.0, y: 40.0, w: 1896.0, h: 960.0 };
    let corner = |x, y, w, h| panel_corner(desk, (344.0, 115.0), Some(Area { x, y, w, h }));
    let usual = (1564.0, 40.0);
    assert_eq!(panel_corner(desk, (344.0, 115.0), None), usual);
    assert_eq!(corner(400.0, 136.0, 1120.0, 763.0), usual);
    assert_eq!(corner(700.0, 40.0, 1200.0, 700.0), (12.0, 40.0));
    assert_eq!(corner(0.0, 0.0, 1920.0, 700.0), (1564.0, 885.0));
    assert_eq!(corner(600.0, 0.0, 1320.0, 1080.0), (12.0, 40.0));
    assert_eq!(corner(0.0, 0.0, 1920.0, 1080.0), usual, "a window over the whole screen");
}

/// "Save and Shut Down" with an editor and a program that must close.
fn saves(returns: bool) -> Desk {
    let mut desk = Desk::new(&[(1, "Editor", ASKS), (2, "Player", ASKS)]);
    desk.program(1).returns = returns;
    desk.end.request(Goal::PowerOff, Origin::Person, desk.now).unwrap();
    desk.end.bring_back();
    desk
}

#[test]
fn a_program_that_comes_back_gets_no_question() {
    let mut desk = saves(true);
    assert_eq!(desk.pass(), [Step::Save(1), Step::Ask(2)]);
    let view = desk.view();
    assert_eq!(view.title, "The computer saves and shuts down");
    assert_eq!(view.lines[0], "Editor is being saved and comes back at the next start.");
    desk.ends(1);
    desk.ends(2);
    assert_eq!(desk.pass(), [Step::Eject]);
}

#[test]
fn a_program_that_hangs_or_stays_silent_keeps_no_memory() {
    let mut desk = saves(true);
    desk.program(1).hangs = true;
    assert_eq!(desk.pass(), [Step::Ask(1), Step::Ask(2)]);

    let mut desk = saves(true);
    desk.program(1).alive_ns = desk.now - SILENT_NS;
    assert_eq!(desk.pass(), [Step::Ask(1), Step::Ask(2)]);
    desk.end.anyway(desk.now);
    assert_eq!(desk.wait(1, 0), [Step::End(1), Step::End(2)]);
}

#[test]
fn a_program_that_cannot_be_saved_after_all_gets_the_question() {
    let mut desk = saves(true);
    assert_eq!(desk.pass(), [Step::Save(1), Step::Ask(2)]);
    desk.program(1).returns = false;
    assert_eq!(desk.wait(1, 0), [Step::Ask(1)]);
}

/// Both programs have ended, and the disks have this state.
fn at_the_disks(disks: Disks) -> Desk {
    let mut desk = saves(true);
    desk.pass();
    desk.ends(1);
    desk.ends(2);
    assert_eq!(desk.pass(), [Step::Eject]);
    desk.disks = disks;
    assert_eq!(desk.wait(3600, 0), [], "only the person decides");
    desk
}

#[test]
fn memory_without_a_place_on_the_disk_waits_for_the_person() {
    for (full, line) in [
        (true, "The disk has no place for the memory of Editor. Editor starts new and loses its unsaved work."),
        (false, "CranOS cannot write the memory of Editor to the disk. Editor starts new and loses its unsaved work."),
    ] {
        let lost = Disks::Lost { names: vec!["Editor".into()], full };
        let mut desk = at_the_disks(lost.clone());
        let view = desk.view();
        assert_eq!((view.lines[0].as_str(), view.asks, view.cancel), (line, true, true));
        assert_eq!(view.anyway, Some("Shut Down Anyway"));
        desk.end.anyway(desk.now);
        assert_eq!(desk.pass(), [Step::GoWithout], "the volumes are still open");
        assert_eq!(desk.pass(), [], "one click gives one answer");
        desk.disks = Disks::Saving;
        assert_eq!(desk.pass(), []);
        desk.disks = Disks::Clean;
        assert_eq!(desk.pass(), [Step::Finish(Goal::PowerOff)]);

        let mut desk = at_the_disks(lost);
        assert_eq!(desk.end.cancel(), []);
        assert!(!desk.end.is_active());
    }
}

#[test]
fn a_list_that_is_not_saved_waits_for_the_person() {
    let mut desk = at_the_disks(Disks::Unlisted);
    let view = desk.view();
    assert_eq!(
        view.lines,
        ["CranOS cannot save the list of open programs. They keep their memory, but you must open them yourself."]
    );
    assert!(view.asks && view.cancel);
    desk.end.anyway(desk.now);
    assert_eq!(desk.pass(), [Step::GoWithout]);
}

#[test]
fn a_program_without_an_answer_to_the_person_hangs() {
    let mut inputs = Unanswered::default();
    assert!(!inputs.hangs(0, 100 * S), "nobody used it");
    for at in 0..3 {
        assert!(!inputs.hangs(7, 100 * S));
        inputs.input(7, at * S);
    }
    assert!(!inputs.hangs(7, 9 * S), "it can still answer");
    assert!(inputs.hangs(7, 10 * S));
    assert!(!inputs.hangs(8, 10 * S), "a new picture");
    inputs.input(8, 20 * S);
    assert!(!inputs.hangs(8, 100 * S), "one click on an empty place");
}
