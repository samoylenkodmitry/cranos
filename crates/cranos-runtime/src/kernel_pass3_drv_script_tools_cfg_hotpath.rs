#![forbid(unsafe_code)]
//! Pure-safe, `#![no_std]`, zero-allocation hot-path containers and helpers for `cranscript.rs`,
//! `driver_host.rs`, `tools.rs`, `system_config.rs`, `notices.rs`, and `native.rs`.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

/// Copy-on-write shared function table backed by `Rc<Vec<T>>`.
///
/// Cloning handles on closure creation (`Expr::Closure`) and closure invocation
/// (`invoke_closure_hosted`) is an O(1), zero-allocation reference-count increment instead of
/// cloning the full function table `Vec`. Top-level `fn` definitions mutate in place when
/// uniquely owned and copy-on-write only after capture.
#[derive(Clone, Debug)]
pub struct CowFuncTable<T> {
    inner: Rc<Vec<T>>,
}

impl<T> Default for CowFuncTable<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T> CowFuncTable<T> {
    /// Creates an empty shared function table.
    #[inline]
    pub fn new() -> Self {
        Self {
            inner: Rc::new(Vec::new()),
        }
    }

    /// Cheap O(1) zero-allocation handle clone (`Rc::clone`).
    #[inline]
    pub fn clone_handle(&self) -> Self {
        Self {
            inner: Rc::clone(&self.inner),
        }
    }

    /// Borrows all stored function entries as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.inner.as_slice()
    }

    /// Returns an iterator over stored function entries.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.inner.iter()
    }

    /// Returns the number of stored function entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` when no function entries are defined.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Current strong reference count of the underlying table.
    #[inline]
    pub fn strong_count(&self) -> usize {
        Rc::strong_count(&self.inner)
    }

    /// Updates an existing entry matching `matches` in place (copy-on-write if shared) or appends
    /// the entry produced by `make_new`.
    pub fn upsert_cow(
        &mut self,
        mut matches: impl FnMut(&T) -> bool,
        update: impl FnOnce(&mut T),
        make_new: impl FnOnce() -> T,
    ) where
        T: Clone,
    {
        let vec = Rc::make_mut(&mut self.inner);
        if let Some(slot) = vec.iter_mut().find(|entry| matches(entry)) {
            update(slot);
        } else {
            vec.push(make_new());
        }
    }
}

/// Builds the 2-level `[captured, params]` lexical scope stack for a hosted closure invocation in
/// a single pre-sized allocation, skipping unnecessary global-constant initialization and
/// subsequent scope-vector clearing/reallocation.
pub fn build_closure_scopes<K, V>(
    captured: &[(K, V)],
    params: &[K],
    args: impl IntoIterator<Item = V>,
    default_val: impl Fn() -> V,
) -> Vec<Vec<(K, V)>>
where
    K: Clone,
    V: Clone,
{
    let cap = if captured.is_empty() {
        Vec::new()
    } else {
        let mut v = Vec::with_capacity(captured.len());
        v.extend(captured.iter().cloned());
        v
    };
    let frame = if params.is_empty() {
        Vec::new()
    } else {
        let mut v = Vec::with_capacity(params.len());
        let mut arg_iter = args.into_iter();
        for p in params {
            v.push((p.clone(), arg_iter.next().unwrap_or_else(&default_val)));
        }
        v
    };
    alloc::vec![cap, frame]
}

/// Flattens lexical scopes from outermost to innermost directly into `out`, applying inner
/// variable shadowing while reusing `out`'s existing heap capacity.
pub fn flatten_scopes_into<K, V>(scopes: &[Vec<(K, V)>], out: &mut Vec<(K, V)>)
where
    K: Clone + Eq,
    V: Clone,
{
    out.clear();
    let total: usize = scopes.iter().map(Vec::len).sum();
    if total == 0 {
        return;
    }
    if out.capacity() < total {
        out.reserve(total - out.capacity());
    }
    if scopes.len() == 1 {
        out.extend(scopes[0].iter().cloned());
        return;
    }
    for scope in scopes {
        for (k, v) in scope {
            if let Some((_, slot)) = out.iter_mut().find(|(n, _)| n == k) {
                *slot = v.clone();
            } else {
                out.push((k.clone(), v.clone()));
            }
        }
    }
}

/// Replaces `dst`'s contents with `src`, reusing `dst`'s existing heap allocation whenever
/// capacity already suffices.
#[inline]
pub fn assign_copy_slice_reusing_capacity<T: Copy>(dst: &mut Vec<T>, src: &[T]) {
    dst.clear();
    dst.extend_from_slice(src);
}

/// Returns the longest valid UTF-8 prefix of `s` whose byte length is `<= max_bytes`, with zero
/// heap allocations.
#[inline]
pub fn truncate_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Appends a JSON array formed from pre-encoded JSON element slices directly into `out` without
/// clearing existing contents.
pub fn append_raw_json_array_into<'a>(
    out: &mut String,
    items: impl ExactSizeIterator<Item = &'a str> + Clone,
) {
    let extra: usize = 2 + items.clone().map(|s| s.len() + 1).sum::<usize>();
    let avail = out.capacity().saturating_sub(out.len());
    if avail < extra {
        out.reserve(extra - avail);
    }
    out.push('[');
    for (idx, item) in items.enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(item);
    }
    out.push(']');
}

/// Clears `out` and writes a JSON array formed from pre-encoded JSON element slices.
#[inline]
pub fn write_raw_json_array_into<'a>(
    out: &mut String,
    items: impl ExactSizeIterator<Item = &'a str> + Clone,
) {
    out.clear();
    append_raw_json_array_into(out, items);
}
