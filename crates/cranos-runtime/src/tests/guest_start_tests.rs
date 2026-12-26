use super::*;

#[derive(Debug, Default, PartialEq)]
struct Status {
    text: &'static str,
    last_error: &'static str,
}

#[test]
fn a_new_guest_does_not_show_the_status_of_the_last_one() {
    let mut status = Status { text: "the program ended", last_error: "it needs more memory" };
    let mut line = None;
    queue(&mut status, &mut line, |status: &mut Status| status.text = "the program began");

    // A person asks before the core of the guest had a turn.
    assert_eq!(status, Status::default());

    line.take().expect("the guest waits for its core")(&mut status);
    assert_eq!(status.text, "the program began");
}
