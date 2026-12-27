use cranos_runtime::close_wait::{
    CloseWait, Order, Progress, SAVE_NS, SaveOrder, Step, TAKE_NS, cannot_save_text,
};

const END: Order = Order::SaveAndEnd;

fn with_copies() -> SaveOrder {
    let order = SaveOrder::new();
    order.open(true);
    order
}

#[test]
fn a_guest_reads_its_order_until_it_is_done() {
    let order = SaveOrder::new();
    assert_eq!((order.take(), order.progress()), (0, Progress::Done));
    order.give(Order::Checkpoint);
    assert_eq!(order.progress(), Progress::Open);
    assert_eq!(
        (order.take(), order.take(), order.progress()),
        (1, 1, Progress::Taken)
    );
    order.give(END);
    assert_eq!((order.progress(), order.take()), (Progress::Open, 2));
    order.clear();
    assert_eq!((order.take(), order.progress()), (0, Progress::Done));
}

#[test]
fn a_program_that_still_saves_is_not_ended_by_force() {
    let order = with_copies();
    order.give(END);
    let mut wait = CloseWait::new(0, 0);
    assert_eq!(wait.update(TAKE_NS - 1, Some(&order)), Step::Wait);
    order.take();
    assert_eq!(wait.update(TAKE_NS, Some(&order)), Step::TellSlow);
    assert_eq!(wait.update(TAKE_NS + 1, Some(&order)), Step::Wait);
    assert_eq!(wait.update(TAKE_NS + SAVE_NS - 1, Some(&order)), Step::Wait);
    assert_eq!(order.take(), 2, "the order stays");
    let late = TAKE_NS + SAVE_NS;
    assert_eq!(wait.update(late, Some(&order)), Step::Quit);
}

#[test]
fn a_program_without_a_copy_still_writes_its_files() {
    let order = SaveOrder::new();
    // A program with a mounted folder never starts from a copy.
    order.give(END);
    assert_eq!(
        (order.wants_copy(), order.take(), order.wants_copy()),
        (false, 2, false)
    );
    order.open(true);
    assert_eq!((order.copies(), order.progress()), (true, Progress::Done));
    order.give(END);
    assert_eq!(
        (order.wants_copy(), order.take(), order.wants_copy()),
        (true, 2, true)
    );
    order.give(Order::WriteAndEnd);
    assert_eq!(
        (order.wants_copy(), order.take(), order.wants_copy()),
        (false, 2, false)
    );
    assert_eq!(order.progress(), Progress::Taken);
    // The next guest gets a new order.
    order.open(false);
    assert_eq!((order.copies(), order.take()), (false, 0));
}

#[test]
fn only_a_guest_that_ends_with_a_copy_can_leave_its_card() {
    let order = with_copies();
    assert!(!order.ends_with_copy());
    order.give(END);
    assert!(order.ends_with_copy());
    order.take();
    assert!(order.ends_with_copy());
    for other in [Order::Checkpoint, Order::WriteAndEnd] {
        order.give(other);
        assert!(!order.ends_with_copy(), "{other:?}");
    }
    order.open(false);
    order.give(END);
    assert!(
        !order.ends_with_copy(),
        "this program never starts from a copy"
    );
}

#[test]
fn a_program_that_never_asks_for_its_order_ends_in_the_ordinary_way() {
    let order = with_copies();
    order.give(END);
    let mut wait = CloseWait::new(0, 5);
    assert_eq!(wait.update(TAKE_NS + 4, Some(&order)), Step::Wait);
    assert_eq!(wait.update(TAKE_NS + 5, Some(&order)), Step::Quit);
    assert_eq!(
        order.take(),
        0,
        "a program that shows a question must not stand still"
    );
}

#[test]
fn a_program_that_could_not_save_ends_in_the_ordinary_way() {
    let order = with_copies();
    order.give(END);
    order.take();
    let mut quick = CloseWait::new(0, 0);
    let mut slow = quick;
    assert_eq!(slow.update(TAKE_NS, Some(&order)), Step::TellSlow);
    order.clear();
    assert_eq!(quick.update(TAKE_NS, Some(&order)), Step::Quit);

    let failed = 2 * TAKE_NS;
    assert_eq!(slow.update(failed, Some(&order)), Step::Wait);
    assert_eq!(slow.update(failed + TAKE_NS - 1, Some(&order)), Step::Wait);
    assert_eq!(slow.update(failed + TAKE_NS, Some(&order)), Step::Quit);
}

#[test]
fn a_program_without_a_way_to_save_does_not_wait() {
    let mut wait = CloseWait::new(0, 0);
    wait.cannot_save(7);
    assert_eq!(wait.update(7, None), Step::Quit);
}

#[test]
fn a_program_goes_on_when_its_guest_cannot_save() {
    let order = with_copies();
    order.give(END);
    let mut wait = CloseWait::new(0, 0);
    order.take();
    assert_eq!(wait.update(1, Some(&order)), Step::Wait);
    assert!(order.refuse(), "the unsaved work is only in the program");
    // The desktop asks at once, and the guest gets the order no second time.
    assert_eq!(
        (wait.update(2, Some(&order)), order.take()),
        (Step::Quit, 0)
    );
    assert!(
        !order.copies(),
        "the next close is a question from the start"
    );

    // A copy of an open program. The guest must not stand still again and again.
    let order = with_copies();
    order.give(Order::Checkpoint);
    assert_eq!((order.take(), order.refuse(), order.take()), (1, true, 0));

    // The desktop took the order back before the report.
    let order = with_copies();
    assert!(order.refuse());

    // The person has accepted the loss.
    let order = with_copies();
    order.give(Order::WriteAndEnd);
    assert_eq!((order.take(), order.refuse(), order.take()), (2, false, 2));
}

#[test]
fn the_log_names_the_program_that_holds_the_graphics_card() {
    let text = cannot_save_text("Notes", u64::from_le_bytes(*b"gedit\0\0\0"));
    assert_eq!(
        text,
        "Notes: CranOS cannot keep the memory, because the program 'gedit' in the container holds the graphics card"
    );
    assert!(cannot_save_text("Notes", u64::from_le_bytes(*b"long-nam")).contains("'long-nam'"));
    // A guest can send anything.
    assert!(
        cannot_save_text("Notes", u64::from_le_bytes(*b"\x1b[31m\0\0\0"))
            .contains("because a program in")
    );
}
