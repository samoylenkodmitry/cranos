use cranos_runtime::close_wait::{CloseWait, Order, Progress, SAVE_NS, SaveOrder, Step, TAKE_NS};

const END: Order = Order::SaveAndEnd;

#[test]
fn a_guest_reads_its_order_until_it_is_done() {
    let order = SaveOrder::new();
    assert_eq!((order.take(), order.progress()), (0, Progress::Done));
    order.give(Order::Checkpoint);
    assert_eq!(order.progress(), Progress::Open);
    assert_eq!((order.take(), order.take(), order.progress()), (1, 1, Progress::Taken));
    order.give(END);
    assert_eq!((order.progress(), order.take()), (Progress::Open, 2));
    order.clear();
    assert_eq!((order.take(), order.progress()), (0, Progress::Done));
}

#[test]
fn a_program_that_still_saves_is_not_ended_by_force() {
    let order = SaveOrder::new();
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
    assert_eq!((order.wants_copy(), order.take(), order.wants_copy()), (false, 2, false));
    order.open(true);
    assert_eq!((order.copies(), order.progress()), (true, Progress::Done));
    order.give(END);
    assert_eq!((order.wants_copy(), order.take(), order.wants_copy()), (true, 2, true));
    order.give(Order::WriteAndEnd);
    assert_eq!((order.wants_copy(), order.take(), order.wants_copy()), (false, 2, false));
    assert_eq!(order.progress(), Progress::Taken);
    // The next guest gets a new order.
    order.open(false);
    assert_eq!((order.copies(), order.take()), (false, 0));
}

#[test]
fn a_program_that_never_asks_for_its_order_ends_in_the_ordinary_way() {
    let order = SaveOrder::new();
    order.give(END);
    let mut wait = CloseWait::new(0, 5);
    assert_eq!(wait.update(TAKE_NS + 4, Some(&order)), Step::Wait);
    assert_eq!(wait.update(TAKE_NS + 5, Some(&order)), Step::Quit);
    assert_eq!(order.take(), 0, "a program that shows a question must not stand still");
}

#[test]
fn a_program_that_could_not_save_ends_in_the_ordinary_way() {
    let order = SaveOrder::new();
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
