use cranos_runtime::guest_start::queue;

#[derive(Default)]
struct Status {
    text: String,
    last_error: String,
}

#[test]
fn a_new_guest_does_not_show_the_status_of_the_last_one() {
    let mut status = Status { text: "the program ended".into(), last_error: "it needs more memory".into() };
    let mut line = None;
    queue(&mut status, &mut line, |status: &mut Status| status.text.push_str("the program began"));

    // A person asks before the core of the guest had a turn.
    assert_eq!((status.text.as_str(), status.last_error.as_str()), ("", ""));

    line.take().expect("the guest waits for its core")(&mut status);
    assert_eq!(status.text, "the program began");
}
