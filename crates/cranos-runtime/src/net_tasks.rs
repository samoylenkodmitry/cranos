#![forbid(unsafe_code)]
//! Cooperative non-blocking task primitives and DNS reply parsing for bare-metal network I/O.
//!
//! Used by the kernel desktop loop to run DNS, TCP, TLS 1.3, Web Reader, and App Installer
//! package searches across frames without blocking input, rendering, or guest disk servicing.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};

/// Polls an `Unpin` future once with [`Waker::noop`].
pub fn poll_once<F: Future + Unpin>(fut: &mut F) -> Poll<F::Output> {
    let mut cx = Context::from_waker(Waker::noop());
    Pin::new(fut).poll(&mut cx)
}

/// Polls two futures concurrently until both complete.
pub struct Join2<A: Future, B: Future> {
    a: Option<Pin<Box<A>>>,
    b: Option<Pin<Box<B>>>,
    out_a: Option<A::Output>,
    out_b: Option<B::Output>,
}

/// Joins two futures so their network waits overlap concurrently.
pub fn join2<A: Future, B: Future>(a: A, b: B) -> Join2<A, B> {
    Join2 {
        a: Some(Box::pin(a)),
        b: Some(Box::pin(b)),
        out_a: None,
        out_b: None,
    }
}

impl<A: Future, B: Future> Unpin for Join2<A, B> {}

impl<A: Future, B: Future> Future for Join2<A, B> {
    type Output = (A::Output, B::Output);

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if let Some(fa) = this.a.as_mut()
            && let Poll::Ready(v) = fa.as_mut().poll(cx)
        {
            this.out_a = Some(v);
            this.a = None;
        }
        if let Some(fb) = this.b.as_mut()
            && let Poll::Ready(v) = fb.as_mut().poll(cx)
        {
            this.out_b = Some(v);
            this.b = None;
        }
        if this.out_a.is_some() && this.out_b.is_some() {
            let a = this.out_a.take().expect("checked is_some");
            let b = this.out_b.take().expect("checked is_some");
            Poll::Ready((a, b))
        } else {
            Poll::Pending
        }
    }
}

type BoxedTask<T> = Pin<Box<dyn Future<Output = T>>>;

/// Error returned when a [`BoundedTaskQueue`] has reached its fixed capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaskQueueFull;

/// Single-slot cooperative task runner where starting a new task immediately cancels and drops
/// any previous in-flight future (running its `Drop` cleanup).
pub struct NetTaskSlot<T> {
    next_gen: u64,
    active: Option<(u64, BoxedTask<T>)>,
}

impl<T> Default for NetTaskSlot<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> NetTaskSlot<T> {
    /// Creates an idle task slot.
    pub const fn new() -> Self {
        Self {
            next_gen: 1,
            active: None,
        }
    }

    /// Returns `true` when a task is currently in flight.
    pub fn is_busy(&self) -> bool {
        self.active.is_some()
    }

    /// Starts `fut`, dropping any superseded in-flight task immediately, and returns its generation.
    pub fn start<F>(&mut self, fut: F) -> u64
    where
        F: Future<Output = T> + 'static,
    {
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        self.active = Some((generation, Box::pin(fut)));
        generation
    }

    /// Cancels and drops any in-flight task.
    pub fn cancel(&mut self) {
        self.active = None;
    }

    /// Polls the active task once, returning `(generation, output)` on completion.
    pub fn poll(&mut self) -> Option<(u64, T)> {
        let (generation, fut) = self.active.as_mut()?;
        let generation = *generation;
        match poll_once(fut) {
            Poll::Ready(out) => {
                self.active = None;
                Some((generation, out))
            }
            Poll::Pending => None,
        }
    }
}

/// Bounded queue of concurrent keyed tasks with explicit liveness pruning (e.g. disconnected
/// HTTP API connections).
pub struct BoundedTaskQueue<K, T, const CAP: usize> {
    tasks: Vec<(K, BoxedTask<T>)>,
}

impl<K, T, const CAP: usize> Default for BoundedTaskQueue<K, T, CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, T, const CAP: usize> BoundedTaskQueue<K, T, CAP> {
    /// Creates an empty bounded queue.
    pub const fn new() -> Self {
        Self { tasks: Vec::new() }
    }

    /// Returns the number of currently active tasks.
    pub fn len(&self) -> usize {
        self.tasks.len()
    }

    /// Returns `true` when no tasks are active.
    pub fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    /// Enqueues a task if capacity allows; returns `Err(TaskQueueFull)` when full.
    pub fn spawn<F>(&mut self, key: K, fut: F) -> Result<(), TaskQueueFull>
    where
        F: Future<Output = T> + 'static,
    {
        if self.tasks.len() >= CAP {
            return Err(TaskQueueFull);
        }
        if self.tasks.capacity() == 0 {
            self.tasks.reserve(CAP.min(16));
        }
        self.tasks.push((key, Box::pin(fut)));
        Ok(())
    }

    /// Drops any task whose key fails `keep` (e.g. a disconnected client socket).
    pub fn retain_keys(&mut self, mut keep: impl FnMut(&K) -> bool) {
        self.tasks.retain(|(k, _)| keep(k));
    }

    /// Polls every queued task once with zero allocations, passing each `(key, output)` in
    /// order to `on_done` as soon as it becomes ready.
    pub fn poll_each(&mut self, mut on_done: impl FnMut(K, T)) {
        let mut i = 0usize;
        while i < self.tasks.len() {
            match poll_once(&mut self.tasks[i].1) {
                Poll::Ready(out) => {
                    let (k, _) = self.tasks.remove(i);
                    on_done(k, out);
                }
                Poll::Pending => {
                    i += 1;
                }
            }
        }
    }

    /// Polls every queued task once, clearing and appending all completions in order into `done`.
    pub fn poll_all_into(&mut self, done: &mut Vec<(K, T)>) {
        done.clear();
        self.poll_each(|k, out| done.push((k, out)));
    }

    /// Polls every queued task once and returns all completions in order.
    pub fn poll_all(&mut self) -> Vec<(K, T)> {
        let mut done = Vec::new();
        self.poll_all_into(&mut done);
        done
    }
}

/// Single-flight cooperative task shared by multiple keyed waiters (for example concurrent
/// read-only `GET /config` clients).
///
/// Concurrent callers attach to the in-flight future instead of duplicating work or exhausting
/// [`BoundedTaskQueue`]. When every waiter disconnects, the in-flight future is cancelled and
/// dropped immediately. A state-mutating caller can call [`Self::restart_with`] to cancel any
/// pre-mutation snapshot and deliver the newer result to all remaining waiters.
pub struct CoalescedTask<K, T, const MAX_WAITERS: usize> {
    slot: NetTaskSlot<T>,
    waiters: Vec<K>,
}

impl<K, T, const MAX_WAITERS: usize> Default for CoalescedTask<K, T, MAX_WAITERS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, T, const MAX_WAITERS: usize> CoalescedTask<K, T, MAX_WAITERS> {
    /// Creates an idle coalesced task with no waiters.
    pub const fn new() -> Self {
        Self {
            slot: NetTaskSlot::new(),
            waiters: Vec::new(),
        }
    }

    /// Returns `true` when an underlying future is currently in flight.
    pub fn is_busy(&self) -> bool {
        self.slot.is_busy()
    }

    /// Returns the number of currently attached waiters.
    pub fn waiter_count(&self) -> usize {
        self.waiters.len()
    }

    /// Removes waiters that fail `keep` and cancels the in-flight future if none remain.
    pub fn retain_waiters(&mut self, mut keep: impl FnMut(&K) -> bool) {
        self.waiters.retain(|k| keep(k));
        if self.waiters.is_empty() && self.slot.is_busy() {
            self.slot.cancel();
        }
    }

    fn attach_waiter(&mut self, key: K, keep: impl FnMut(&K) -> bool) -> Result<(), TaskQueueFull>
    where
        K: PartialEq,
    {
        self.retain_waiters(keep);
        if !self.waiters.contains(&key) {
            if self.waiters.len() >= MAX_WAITERS {
                return Err(TaskQueueFull);
            }
            if self.waiters.capacity() == 0 {
                self.waiters.reserve(MAX_WAITERS.min(24));
            }
            self.waiters.push(key);
        }
        Ok(())
    }

    /// Prunes disconnected waiters, attaches `key`, and starts `make_fut()` only if no future is
    /// already in flight.
    pub fn attach_or_start<F>(
        &mut self,
        key: K,
        keep: impl FnMut(&K) -> bool,
        make_fut: impl FnOnce() -> F,
    ) -> Result<(), TaskQueueFull>
    where
        K: PartialEq,
        F: Future<Output = T> + 'static,
    {
        self.attach_waiter(key, keep)?;
        if !self.slot.is_busy() {
            self.slot.start(make_fut());
        }
        Ok(())
    }

    /// Prunes disconnected waiters, attaches `key`, and unconditionally restarts the in-flight
    /// future with `make_fut()` so all waiters observe post-mutation state.
    pub fn restart_with<F>(
        &mut self,
        key: K,
        keep: impl FnMut(&K) -> bool,
        make_fut: impl FnOnce() -> F,
    ) -> Result<(), TaskQueueFull>
    where
        K: PartialEq,
        F: Future<Output = T> + 'static,
    {
        self.attach_waiter(key, keep)?;
        self.slot.start(make_fut());
        Ok(())
    }

    /// Polls the in-flight future once; when ready, delivers the output alongside all currently
    /// attached waiters and clears the waiter list while retaining its buffer capacity.
    pub fn poll_into(&mut self, mut on_done: impl FnMut(&[K], T)) {
        if self.waiters.is_empty() {
            if self.slot.is_busy() {
                self.slot.cancel();
            }
            return;
        }
        if let Some((_, out)) = self.slot.poll() {
            on_done(&self.waiters, out);
            self.waiters.clear();
        }
    }
}

/// Parses an RFC 1035 DNS reply payload matching `expected_txid` and extracts the first IPv4 A record.
///
/// Returns `None` if the payload is shorter than the 12-byte DNS header or has a different transaction ID.
/// Returns `Some(Ok(ip))` for the first valid A record, or `Some(Err(..))` if the matching reply has none.
pub fn parse_dns_a_record(
    expected_txid: u16,
    dns_payload: &[u8],
) -> Option<Result<[u8; 4], &'static str>> {
    if dns_payload.len() < 12 {
        return None;
    }
    if u16::from_be_bytes([dns_payload[0], dns_payload[1]]) != expected_txid {
        return None;
    }
    let qdcount = u16::from_be_bytes([dns_payload[4], dns_payload[5]]) as usize;
    let ancount = u16::from_be_bytes([dns_payload[6], dns_payload[7]]) as usize;
    let mut o = 12usize;
    for _ in 0..qdcount {
        o = skip_dns_name(dns_payload, o)?;
        o = o.checked_add(4)?; // QTYPE + QCLASS
        if o > dns_payload.len() {
            return Some(Err("DNS response truncated in question"));
        }
    }
    for _ in 0..ancount {
        let Some(after_name) = skip_dns_name(dns_payload, o) else {
            break;
        };
        o = after_name;
        if o + 10 > dns_payload.len() {
            break;
        }
        let rtype = u16::from_be_bytes([dns_payload[o], dns_payload[o + 1]]);
        let rclass = u16::from_be_bytes([dns_payload[o + 2], dns_payload[o + 3]]);
        let rdlen = u16::from_be_bytes([dns_payload[o + 8], dns_payload[o + 9]]) as usize;
        o += 10;
        if o + rdlen > dns_payload.len() {
            break;
        }
        if rtype == 1 && rclass == 1 && rdlen == 4 {
            return Some(Ok([
                dns_payload[o],
                dns_payload[o + 1],
                dns_payload[o + 2],
                dns_payload[o + 3],
            ]));
        }
        o += rdlen;
    }
    Some(Err("DNS response contained no A record"))
}

fn skip_dns_name(buf: &[u8], mut o: usize) -> Option<usize> {
    let mut labels = 0usize;
    while o < buf.len() && labels < 128 {
        let len = buf[o];
        if len == 0 {
            return Some(o + 1);
        }
        if (len & 0xC0) == 0xC0 {
            return (o + 2 <= buf.len()).then_some(o + 2);
        }
        if (len & 0xC0) != 0 {
            return None;
        }
        o = o.checked_add(1 + len as usize)?;
        labels += 1;
    }
    None
}

/// Desktop App Installer search state with generation-based staleness protection.
///
/// Read-only HTTP API searches (`GET /apps/search`) never mutate this state, so a late
/// HTTP search reply can never overwrite the user's desktop query, results, or selection.
#[derive(Clone, Debug)]
pub struct DesktopSearchState<H, S> {
    pub query: alloc::string::String,
    pub searching: bool,
    pub search_gen: u64,
    pub status: alloc::string::String,
    pub error: Option<alloc::string::String>,
    pub results: Vec<H>,
    pub selected: Option<(alloc::string::String, S)>,
    selected_spare: alloc::string::String,
    error_spare: alloc::string::String,
}

impl<H: Clone, S: Copy + PartialEq> DesktopSearchState<H, S> {
    /// Creates an empty search state before the first search.
    pub const fn new() -> Self {
        Self {
            query: alloc::string::String::new(),
            searching: false,
            search_gen: 0,
            status: alloc::string::String::new(),
            error: None,
            results: Vec::new(),
            selected: None,
            selected_spare: alloc::string::String::new(),
            error_spare: alloc::string::String::new(),
        }
    }

    /// Returns a borrowed slice of the currently visible desktop results (`featured` before any search).
    pub fn visible_results_ref<'a>(&'a self, featured: &'a [H]) -> &'a [H] {
        if self.results.is_empty() && self.query.is_empty() {
            featured
        } else {
            &self.results
        }
    }

    /// Returns the results currently visible in the desktop UI (`featured()` before any search).
    pub fn visible_results(&self, featured: impl FnOnce() -> Vec<H>) -> Vec<H> {
        if self.results.is_empty() && self.query.is_empty() {
            featured()
        } else {
            self.results.clone()
        }
    }

    fn park_selected(&mut self) {
        if let Some((mut buf, _)) = self.selected.take() {
            buf.clear();
            self.selected_spare = buf;
        }
    }

    fn park_error(&mut self) {
        if let Some(mut buf) = self.error.take() {
            buf.clear();
            self.error_spare = buf;
        }
    }

    fn begin_core(
        &mut self,
        raw_query: &str,
        featured: impl FnOnce() -> Vec<H>,
    ) -> Result<Option<u64>, &'static str> {
        let query = raw_query.trim();
        if query.is_empty() {
            self.search_gen = self.search_gen.wrapping_add(1).max(1);
            self.searching = false;
            self.query.clear();
            self.results = featured();
            self.park_selected();
            self.status.clear();
            self.status.push_str("Showing featured Arch & AUR packages");
            self.park_error();
            return Ok(None);
        }
        if query.len() > 64 {
            return Err("Search query too long");
        }
        self.search_gen = self.search_gen.wrapping_add(1).max(1);
        let search_gen = self.search_gen;
        self.searching = true;
        self.query.clear();
        self.query.push_str(query);
        self.results.clear();
        self.park_selected();
        self.park_error();
        self.status.clear();
        self.status.push_str("Searching Arch & AUR for '");
        self.status.push_str(query);
        self.status.push_str("'...");
        Ok(Some(search_gen))
    }

    /// Starts a desktop search or clears back to `featured` packages when `raw_query` is empty,
    /// reusing existing buffers and returning only the new search generation.
    pub fn begin_query(
        &mut self,
        raw_query: &str,
        featured: impl FnOnce() -> Vec<H>,
    ) -> Result<Option<u64>, &'static str> {
        self.begin_core(raw_query, featured)
    }

    /// Starts a desktop search or clears back to `featured` packages when `raw_query` is empty.
    ///
    /// Clears any previous results and selection on a new non-empty query so the UI never displays
    /// stale rows or allows an install click to target a prior search while searching.
    pub fn begin(
        &mut self,
        raw_query: &str,
        featured: impl FnOnce() -> Vec<H>,
    ) -> Result<Option<(u64, alloc::string::String)>, &'static str> {
        let Some(search_gen) = self.begin_core(raw_query, featured)? else {
            return Ok(None);
        };
        Ok(Some((search_gen, self.query.clone())))
    }

    /// Updates the desktop's explicitly selected package when idle and `(name, source)` matches a
    /// currently visible entry (including the initial `featured()` list before any search).
    pub fn select(
        &mut self,
        name: &str,
        source: S,
        featured: impl FnOnce() -> Vec<H>,
        matches_hit: impl Fn(&H, &str, S) -> bool,
    ) -> bool {
        if self.searching {
            return false;
        }
        let found = if self.results.is_empty() && self.query.is_empty() {
            featured().iter().any(|h| matches_hit(h, name, source))
        } else {
            self.results.iter().any(|h| matches_hit(h, name, source))
        };
        if !found {
            return false;
        }
        self.set_selected(name, source);
        self.park_error();
        true
    }

    /// Same as [`Self::select`], borrowing `featured` without allocating a temporary vector.
    pub fn select_ref(
        &mut self,
        name: &str,
        source: S,
        featured: &[H],
        matches_hit: impl Fn(&H, &str, S) -> bool,
    ) -> bool {
        if self.searching {
            return false;
        }
        let list = self.visible_results_ref(featured);
        if !list.iter().any(|h| matches_hit(h, name, source)) {
            return false;
        }
        self.set_selected(name, source);
        self.park_error();
        true
    }

    fn set_selected(&mut self, name: &str, source: S) {
        if let Some((buf, slot_source)) = &mut self.selected {
            buf.clear();
            buf.push_str(name);
            *slot_source = source;
        } else {
            let mut buf = core::mem::take(&mut self.selected_spare);
            buf.clear();
            buf.push_str(name);
            self.selected = Some((buf, source));
        }
    }

    /// Applies completed desktop search results in place when `search_gen` matches, moving `hits`
    /// into `self.results` without cloning hits or status buffers.
    pub fn finish_in_place(
        &mut self,
        search_gen: u64,
        query: &str,
        hits: Vec<H>,
        errors: &[alloc::string::String],
        hit_key: impl Fn(&H, &mut alloc::string::String) -> S,
    ) -> Option<Result<&[H], &str>> {
        if self.search_gen != search_gen {
            return None;
        }
        self.searching = false;
        self.query.clear();
        self.query.push_str(query);
        self.results = hits;
        if let Some(first) = self.results.first() {
            let mut key_buf = match self.selected.take() {
                Some((mut s, _)) => {
                    s.clear();
                    s
                }
                None => {
                    let mut s = core::mem::take(&mut self.selected_spare);
                    s.clear();
                    s
                }
            };
            let source = hit_key(first, &mut key_buf);
            self.selected = Some((key_buf, source));
        } else {
            self.park_selected();
        }

        Self::join_errors_into(&mut self.error, &mut self.error_spare, errors);

        if self.results.is_empty() && !errors.is_empty() {
            self.status.clear();
            self.status.push_str("Search failed");
            return Some(Err(self.error.as_deref().unwrap_or("")));
        }
        self.status.clear();
        self.status.push_str("Found ");
        crate::notices::push_u64_dec(&mut self.status, self.results.len() as u64);
        self.status.push_str(" Arch/AUR package(s) for '");
        self.status.push_str(&self.query);
        self.status.push('\'');
        Some(Ok(&self.results))
    }

    fn join_errors_into(
        slot: &mut Option<alloc::string::String>,
        spare: &mut alloc::string::String,
        errors: &[alloc::string::String],
    ) {
        if errors.is_empty() {
            if let Some(mut buf) = slot.take() {
                buf.clear();
                *spare = buf;
            }
            return;
        }
        let mut buf = slot.take().unwrap_or_else(|| core::mem::take(spare));
        buf.clear();
        for (idx, e) in errors.iter().enumerate() {
            if idx > 0 {
                buf.push_str("; ");
            }
            buf.push_str(e);
        }
        *slot = Some(buf);
    }

    /// Applies completed desktop search results only if `search_gen` is still current.
    ///
    /// Replaces any prior selection with the first hit (or `None` on zero hits).
    pub fn finish(
        &mut self,
        search_gen: u64,
        query: &str,
        hits: Vec<H>,
        errors: Vec<alloc::string::String>,
        hit_key: impl Fn(&H) -> (alloc::string::String, S),
    ) -> Option<Result<Vec<H>, alloc::string::String>> {
        if self.search_gen != search_gen {
            return None;
        }
        self.searching = false;
        self.query.clear();
        self.query.push_str(query);
        self.park_selected();
        self.selected = hits.first().map(hit_key);
        self.results = hits.clone();
        Self::join_errors_into(&mut self.error, &mut self.error_spare, &errors);
        if hits.is_empty() && !errors.is_empty() {
            self.status.clear();
            self.status.push_str("Search failed");
            return Some(Err(self.error.clone().unwrap_or_default()));
        }
        self.status.clear();
        self.status.push_str("Found ");
        crate::notices::push_u64_dec(&mut self.status, hits.len() as u64);
        self.status.push_str(" Arch/AUR package(s) for '");
        self.status.push_str(&self.query);
        self.status.push('\'');
        Some(Ok(hits))
    }
}

impl<H: Clone, S: Copy + PartialEq> Default for DesktopSearchState<H, S> {
    fn default() -> Self {
        Self::new()
    }
}
