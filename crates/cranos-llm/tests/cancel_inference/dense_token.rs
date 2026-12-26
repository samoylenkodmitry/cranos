//! Run the kernel's dense token protocol with a manually advanced completion queue.
#[path = "../../../cranos-kernel/src/nvgpu_llm/forward.rs"]
mod forward;

use core::task::Poll;
use forward::{Forward, Output};

fn submit(queue: &mut Forward, output: Output) {
    queue
        .submit(0, 5, 10, output, |deadline| {
            assert_eq!(deadline, 4_000_000_010);
            Ok::<_, &str>(())
        })
        .unwrap();
}

#[test]
fn each_unfinished_poll_returns_to_the_desktop_without_touching_output() {
    for output in [Output::Skip, Output::Greedy, Output::Logits] {
        let mut queue = Forward::default();
        submit(&mut queue, output);
        let mut reads = 0;
        let mut polls = 0;
        for turn in 0..20 {
            let result = queue
                .poll(
                    |target, deadline| {
                        polls += 1;
                        assert_eq!(target, 0); // The queue sequence can wrap.
                        assert_eq!(deadline, 4_000_000_010);
                        Ok::<_, &str>(turn == 19)
                    },
                    |mode| {
                        assert_eq!(mode, output);
                        reads += 1;
                        Ok(47)
                    },
                )
                .unwrap();
            assert_eq!(polls, turn + 1);
            if turn < 19 {
                assert_eq!(result, Poll::Pending);
                assert!(queue.pending());
                assert_eq!(reads, 0);
            } else {
                let expected = (output != Output::Skip).then_some(47);
                assert_eq!(result, Poll::Ready((5, expected)));
                assert_eq!(reads, usize::from(expected.is_some()));
                assert!(!queue.pending());
            }
        }
    }
}

#[test]
fn cancel_retains_the_graph_until_the_old_write_retires() {
    let mut queue = Forward::default();
    submit(&mut queue, Output::Logits);
    queue.cancel();
    queue.cancel();
    for done in [false, true] {
        let poll = queue
            .poll::<u32, &str>(|_, _| Ok(done), |_| panic!("read cancelled logits"))
            .unwrap();
        assert_eq!(
            poll,
            if done {
                Poll::Ready((5, None))
            } else {
                Poll::Pending
            }
        );
        assert_eq!(queue.pending(), !done);
    }
    submit(&mut queue, Output::Greedy);
    assert_eq!(
        queue.poll(|_, _| Ok::<_, &str>(true), |_| Ok(9)),
        Ok(Poll::Ready((5, Some(9))))
    );
}

#[test]
fn rejected_submission_and_lost_queue_cannot_publish_a_result() {
    let mut queue = Forward::default();
    assert_eq!(
        queue.submit(1, 0, 1, Output::Greedy, |_| Err("mismatch")),
        Err("mismatch")
    );
    assert!(!queue.pending());
    submit(&mut queue, Output::Greedy);
    for error in ["lost", "timeout"] {
        let result = queue.poll::<u32, _>(|_, _| Err(error), |_| panic!("read failed graph"));
        assert_eq!(result, Err(error));
        assert!(queue.pending());
    }
}

#[test]
fn failed_download_does_not_reuse_a_previous_sample() {
    let mut queue = Forward::default();
    submit(&mut queue, Output::Logits);
    assert_eq!(
        queue.poll::<u32, _>(|_, _| Ok(true), |_| Err("download")),
        Err("download")
    );
    assert!(!queue.pending());
}
