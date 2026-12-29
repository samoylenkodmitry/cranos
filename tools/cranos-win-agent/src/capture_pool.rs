#![forbid(unsafe_code)]

use std::collections::{HashSet, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub const DEFAULT_CAPTURE_WORKERS: usize = 4;
const MAX_PENDING_JOBS: usize = 64;

type JobFn<R> = Box<dyn FnOnce() -> Option<R> + Send + 'static>;
type WakeFn = Arc<dyn Fn() + Send + Sync + 'static>;

struct PoolJob<K, R> {
    key: K,
    seq: u64,
    work: JobFn<R>,
}

struct SharedState<K, R> {
    shutdown: bool,
    in_flight: HashSet<K>,
    pending: VecDeque<PoolJob<K, R>>,
    completed: VecDeque<(K, u64, R)>,
}

pub struct CapturePool<K, R>
where
    K: Copy + Eq + Hash + Send + 'static,
    R: Send + 'static,
{
    state: Arc<(Mutex<SharedState<K, R>>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl<K, R> CapturePool<K, R>
where
    K: Copy + Eq + Hash + Send + 'static,
    R: Send + 'static,
{
    pub fn new(worker_count: usize) -> Self {
        Self::with_wake(worker_count, None)
    }

    pub fn with_wake(worker_count: usize, wake: Option<WakeFn>) -> Self {
        let count = worker_count.clamp(1, 16);
        let state = Arc::new((
            Mutex::new(SharedState {
                shutdown: false,
                in_flight: HashSet::new(),
                pending: VecDeque::new(),
                completed: VecDeque::new(),
            }),
            Condvar::new(),
        ));
        let mut workers = Vec::with_capacity(count);
        for idx in 0..count {
            let shared = Arc::clone(&state);
            let worker_wake = wake.clone();
            let handle = thread::Builder::new()
                .name(format!("cranos-cap-{idx}"))
                .spawn(move || worker_loop(shared, worker_wake))
                .expect("spawn capture worker");
            workers.push(handle);
        }
        Self { state, workers }
    }

    pub fn try_submit<F>(&self, key: K, seq: u64, work: F) -> bool
    where
        F: FnOnce() -> Option<R> + Send + 'static,
    {
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().unwrap();
        if st.shutdown || st.in_flight.contains(&key) || st.pending.len() >= MAX_PENDING_JOBS {
            return false;
        }
        st.in_flight.insert(key);
        st.pending.push_back(PoolJob {
            key,
            seq,
            work: Box::new(work),
        });
        cv.notify_one();
        true
    }

    pub fn is_in_flight(&self, key: K) -> bool {
        let (lock, _) = &*self.state;
        lock.lock().unwrap().in_flight.contains(&key)
    }

    pub fn drain_completed_into(&self, out: &mut Vec<(K, u64, R)>) {
        out.clear();
        let (lock, _) = &*self.state;
        let mut st = lock.lock().unwrap();
        out.extend(st.completed.drain(..));
    }

    pub fn drain_completed(&self) -> Vec<(K, u64, R)> {
        let mut out = Vec::new();
        self.drain_completed_into(&mut out);
        out
    }

    pub fn remove_key(&self, key: K) {
        let (lock, _) = &*self.state;
        let mut st = lock.lock().unwrap();
        let before = st.pending.len();
        st.pending.retain(|job| job.key != key);
        if st.pending.len() != before {
            st.in_flight.remove(&key);
        }
        st.completed.retain(|(k, _, _)| *k != key);
    }

    pub fn clear_completed(&self) {
        let (lock, _) = &*self.state;
        let mut st = lock.lock().unwrap();
        while let Some(job) = st.pending.pop_front() {
            st.in_flight.remove(&job.key);
        }
        st.completed.clear();
    }

    pub fn shutdown(mut self) {
        self.signal_shutdown();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }

    fn signal_shutdown(&self) {
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().unwrap();
        st.shutdown = true;
        st.pending.clear();
        cv.notify_all();
    }
}

impl<K, R> Drop for CapturePool<K, R>
where
    K: Copy + Eq + Hash + Send + 'static,
    R: Send + 'static,
{
    fn drop(&mut self) {
        self.signal_shutdown();
    }
}

fn worker_loop<K, R>(shared: Arc<(Mutex<SharedState<K, R>>, Condvar)>, wake: Option<WakeFn>)
where
    K: Copy + Eq + Hash + Send + 'static,
    R: Send + 'static,
{
    let (lock, cv) = &*shared;
    loop {
        let job = {
            let mut st = lock.lock().unwrap();
            while st.pending.is_empty() && !st.shutdown {
                st = cv.wait(st).unwrap();
            }
            if st.shutdown {
                return;
            }
            st.pending.pop_front()
        };
        let Some(job) = job else {
            continue;
        };
        let result = (job.work)();
        {
            let mut st = lock.lock().unwrap();
            st.in_flight.remove(&job.key);
            if let Some(res) = result {
                // Latest-only per key: supersede an older unconsumed frame in place so stale frames
                // stay strictly bounded to at most one per window without starving sibling windows.
                if let Some(slot) = st.completed.iter_mut().find(|(k, _, _)| *k == job.key) {
                    *slot = (job.key, job.seq, res);
                } else {
                    if st.completed.len() >= MAX_PENDING_JOBS {
                        st.completed.pop_front();
                    }
                    st.completed.push_back((job.key, job.seq, res));
                }
            }
        }
        if let Some(ref notify) = wake {
            notify();
        }
    }
}
