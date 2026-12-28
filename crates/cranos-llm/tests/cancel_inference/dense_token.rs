// Run the kernel's dense token protocol with a manually advanced completion queue.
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

#[path = "../../../cranos-kernel/src/nvgpu_exec/model_fence.rs"]
mod model_fence;

#[test]
fn desktop_release_cannot_complete_a_native_model_token() {
    let mut page = [0u32; 1024];
    let mut fence = model_fence::ModelFence::new(0x3000, 0x8000);
    let (va, target) = fence.next();
    assert_ne!(va, 0x3000);
    assert!(fence.arm(target, 5000));
    page[0] = target + 1;
    assert!(!fence.complete(target, |pa| page[((pa - 0x8000) / 4) as usize]));
    assert_eq!(fence.pending(), Some((target, 5000)));
    assert!(!fence.arm(target + 1, 6000));
    page[((va - 0x3000) / 4) as usize] = target;
    assert!(fence.complete(target, |pa| page[((pa - 0x8000) / 4) as usize]));
    assert_eq!(fence.pending(), None);
    let (_, next) = fence.next();
    assert_eq!(next, target + 1);
    assert!(fence.arm(next, 7000));
    assert!(!fence.complete(next, |pa| page[((pa - 0x8000) / 4) as usize]));
}

#[test]
fn async_patch_dma_transitions_to_compute_and_cancels_before_compute() {
    let mut queue = Forward::default();
    queue.submit_dma(77, 11, 5, 10, Output::Greedy);
    assert!(queue.pending());

    // While patch DMA is still in flight, compute must never be launched.
    let mut launched = 0;
    let pending = queue
        .poll_with_dma::<u32, &str>(
            20,
            |copy_sem, deadline| {
                assert_eq!(copy_sem, 77);
                assert_eq!(deadline, 4_000_000_010);
                Ok(false)
            },
            |_, _| {
                launched += 1;
                Ok(())
            },
            |_, _| panic!("compute polled while DMA pending"),
            |_| panic!("output read while DMA pending"),
        )
        .unwrap();
    assert_eq!(pending, Poll::Pending);
    assert_eq!(launched, 0);

    // Once patch DMA finishes, compute launches once and returns Pending until compute retires.
    let after_dma = queue
        .poll_with_dma::<u32, &str>(
            30,
            |_, _| Ok(true),
            |target, deadline| {
                assert_eq!(target, 11);
                assert_eq!(deadline, 4_000_000_030);
                launched += 1;
                Ok(())
            },
            |_, _| panic!("compute polled on same tick as DMA transition"),
            |_| panic!("output read before compute"),
        )
        .unwrap();
    assert_eq!(after_dma, Poll::Pending);
    assert_eq!(launched, 1);

    let done = queue
        .poll_with_dma::<u32, &str>(
            40,
            |_, _| panic!("DMA polled after compute launched"),
            |_, _| panic!("compute launched twice"),
            |target, deadline| {
                assert_eq!(target, 11);
                assert_eq!(deadline, 4_000_000_030);
                Ok(true)
            },
            |mode| {
                assert_eq!(mode, Output::Greedy);
                Ok(42)
            },
        )
        .unwrap();
    assert_eq!(done, Poll::Ready((5, Some(42))));
    assert!(!queue.pending());

    // Cancelling while patch DMA is still pending retires the copy fence without launching compute.
    queue.submit_dma(88, 12, 100, 105, Output::Logits);
    queue.cancel();
    let still_dma = queue
        .poll_with_dma::<u32, &str>(
            110,
            |copy_sem, _| {
                assert_eq!(copy_sem, 88);
                Ok(false)
            },
            |_, _| panic!("cancelled DMA must never launch compute"),
            |_, _| panic!("cancelled DMA must never poll compute"),
            |_| panic!("cancelled DMA must never read output"),
        )
        .unwrap();
    assert_eq!(still_dma, Poll::Pending);
    assert!(queue.pending());

    let retired = queue
        .poll_with_dma::<u32, &str>(
            120,
            |_, _| Ok(true),
            |_, _| panic!("cancelled DMA must never launch compute"),
            |_, _| panic!("cancelled DMA must never poll compute"),
            |_| panic!("cancelled DMA must never read output"),
        )
        .unwrap();
    assert_eq!(retired, Poll::Ready((100, None)));
    assert!(!queue.pending());
}
