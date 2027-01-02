use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use core::task::{Context, Poll, Waker};

use super::super::{LOADS, changes_after_fault, prefetch_is_done, wipe};
use super::scan::close;
use super::state::{LOOKED, Looked, WORK, Work, due};
use crate::store_key;

fn begin() -> Option<(u64, Work)> {
    let key = store_key::program_key()?;
    Some((due(key)?, Box::pin(close(key))))
}

pub(in super::super) fn step() -> bool {
    let work = WORK.lock().take();
    let pause = !prefetch_is_done() || LOADS.load(Ordering::Acquire) > 0;
    if work.is_none() && pause {
        return false;
    }
    let Some((number, mut work)) = work.or_else(begin) else {
        return false;
    };
    if pause {
        *WORK.lock() = Some((number, work));
        return true;
    }
    wipe::stop();
    match work.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Pending => *WORK.lock() = Some((number, work)),
        Poll::Ready(Ok(looked)) => {
            *LOOKED.lock() = Some(looked);
            wipe::look_again();
        }
        Poll::Ready(Err(error)) => {
            let Some(changes) = changes_after_fault(number) else {
                return true;
            };
            crate::kprintln!(
                "[vm-snapshot-store] a copy from before the password stays as it is: {error}"
            );
            if let Some(key) = store_key::program_key() {
                *LOOKED.lock() = Some(Looked {
                    number,
                    key,
                    changes,
                    open: None,
                    damaged: Vec::new(),
                });
            }
        }
    }
    true
}
