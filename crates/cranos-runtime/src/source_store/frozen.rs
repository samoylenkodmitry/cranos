//! A frozen build is a small projection of a source snapshot. The pinned
//! index covers the plan and every byte the compiler can read from it.
use super::{Index, Objects, Result};
use crate::{
    toolchain::{CHUNK, Id, PAGE, Source, digest, read_index},
    worker::Workspace,
};
use alloc::{
    collections::{BTreeMap, BTreeSet},
    format,
    string::String,
    vec,
    vec::Vec,
};

const MAX_UNITS: usize = 32;
const MAX_BYTES: usize = 16 << 20;
const PLAN: &str = "plan";
const LOCK: &str = "cranos/Cargo.lock";

pub struct Volume {
    index: Index,
    offsets: BTreeMap<Id, (usize, usize)>,
}

struct Payloads<'a, S> {
    disk: &'a mut S,
    offsets: &'a BTreeMap<Id, (usize, usize)>,
}
impl<S: Source + Send> Objects for Payloads<'_, S> {
    async fn read(&mut self, id: Id, limit: usize) -> Result<Vec<u8>> {
        let &(offset, size) = self.offsets.get(&id).ok_or("missing frozen object")?;
        if size > limit {
            return Err("oversized frozen object");
        }
        let mut data = vec![0; size.next_multiple_of(PAGE)];
        for (i, buf) in data.chunks_mut(CHUNK).enumerate() {
            self.disk.read(offset + i * CHUNK, buf).await?;
        }
        data.truncate(size);
        Ok(data)
    }
}

impl Volume {
    pub async fn open(disk: &mut impl Source, pin: Id) -> Result<Option<Self>> {
        let Some(bytes) = read_index(disk, pin, b"CRANSRC1").await? else {
            return Ok(None);
        };
        let index = Index::parse(&bytes).await?;
        if index.total_bytes() > MAX_BYTES
            || index.find(LOCK).is_none_or(|f| f.size == 0)
            || index.find(PLAN).is_none_or(|f| f.size > 32768)
        {
            return Err("invalid frozen source selection");
        }
        let mut offset = PAGE + bytes.len().next_multiple_of(PAGE);
        let mut offsets = BTreeMap::new();
        for file in index.files() {
            if file.path != PLAN
                && !file.path.starts_with("cranos/")
                && !file.path.starts_with("vendor/")
            {
                return Err("unexpected frozen source path");
            }
            match offsets.entry(file.id) {
                alloc::collections::btree_map::Entry::Vacant(e) => {
                    e.insert((offset, file.size));
                    offset += file.size.next_multiple_of(PAGE);
                }
                alloc::collections::btree_map::Entry::Occupied(e) if e.get().1 != file.size => {
                    return Err("conflicting frozen source lengths");
                }
                _ => {}
            }
        }
        if offset != disk.size() {
            return Err("frozen volume length mismatch");
        }
        Ok(Some(Self { index, offsets }))
    }

    pub async fn load(
        &self,
        disk: &mut (impl Source + Send),
        compiler: Id,
    ) -> Result<(Workspace, Plan)> {
        let mut store = Payloads {
            disk,
            offsets: &self.offsets,
        };
        let data = self
            .index
            .find(PLAN)
            .unwrap()
            .load(&mut store, 32768)
            .await?;
        let plan = Plan::parse(&data, &self.index, compiler)?;
        let paths: Vec<_> = self
            .index
            .files()
            .iter()
            .map(|f| f.path())
            .filter(|p| *p != PLAN)
            .collect();
        let ws = self
            .index
            .grant(&mut store, Workspace::default(), &paths)
            .await?;
        Ok((ws, plan))
    }
}

pub struct Plan {
    pub snapshot: Id,
    units: Vec<Unit>,
}

struct Unit {
    name: String,
    edition: String,
    path: String,
    features: Vec<String>,
    deps: Vec<(String, usize)>,
    settings: Settings,
}

/// Only compiler inputs from the pinned plan can reach the invocation.
/// An environment value is always a single value, never an argument string.
#[derive(Default)]
struct Settings {
    flags: Vec<String>,
    env: Vec<(String, String)>,
}

pub struct Invocation {
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub output: String,
}

impl Settings {
    fn record(&mut self, field: &str) -> Result<()> {
        if self.flags.len() + self.env.len() >= 32 {
            return Err("too many frozen compiler settings");
        }
        if let Some(pair) = field.strip_prefix("rustc-env=") {
            let (key, value) = pair.split_once('=').ok_or("invalid frozen environment")?;
            // Allow configuration data only. No rustc, loader or process controls.
            if !key.starts_with("CFG_")
                || !(5..=64).contains(&key.len())
                || !key
                    .bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
                || value.len() > 256
                || !value.bytes().all(|b| (b' '..=b'~').contains(&b))
                || self.env.iter().any(|(k, _)| k == key)
            {
                return Err("invalid or repeated frozen environment key or value");
            }
            self.env.push((key.into(), value.into()));
            return Ok(());
        }
        let (name, check) = if let Some(name) = field.strip_prefix("rustc-cfg=") {
            (name, false)
        } else if let Some(name) = field
            .strip_prefix("rustc-check-cfg=cfg(")
            .and_then(|s| s.strip_suffix(')'))
        {
            (name, true)
        } else {
            return Err("unsupported frozen compiler setting");
        };
        if !ident(name)
            || !name.as_bytes()[0].is_ascii_lowercase()
            || matches!(name, "test" | "debug_assertions" | "feature" | "proc_macro")
        {
            return Err("invalid frozen cfg name");
        }
        let flag = if check {
            format!("--check-cfg=cfg({name})")
        } else {
            format!("--cfg={name}")
        };
        if self.flags.contains(&flag) {
            return Err("duplicate frozen cfg");
        }
        self.flags.push(flag);
        Ok(())
    }
}

fn ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && !s.as_bytes()[0].is_ascii_digit()
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

impl Plan {
    fn parse(bytes: &[u8], index: &Index, compiler: Id) -> Result<Self> {
        let mut rows = core::str::from_utf8(bytes)
            .map_err(|_| "invalid frozen plan encoding")?
            .lines();
        let header: Vec<_> = rows.next().unwrap_or_default().split(' ').collect();
        let [version @ ("v1" | "v2"), toolchain, snapshot] = header.as_slice() else {
            return Err("invalid frozen plan header");
        };
        if digest(toolchain)? != compiler {
            return Err("frozen toolchain mismatch");
        }
        let snapshot = digest(snapshot)?;
        let mut units: Vec<Unit> = Vec::new();
        for row in rows {
            if *version == "v2"
                && let Some(field) = row.strip_prefix("cargo:")
            {
                let unit = units
                    .last_mut()
                    .ok_or("compiler setting before first unit")?;
                unit.settings.record(field)?;
                continue;
            }
            let mut parts = row.split(' ');
            let name = parts.next().unwrap_or_default();
            let edition = parts.next().unwrap_or_default();
            let path = parts.next().unwrap_or_default();
            if units.len() >= MAX_UNITS
                || !ident(name)
                || name == "cranos_hosted"
                || !matches!(edition, "2015" | "2018" | "2021" | "2024")
                || !path.ends_with(".rs")
                || index.find(path).is_none()
            {
                return Err("invalid frozen crate");
            }
            let mut features = Vec::new();
            let mut deps = Vec::new();
            let mut aliases = BTreeSet::new();
            for field in parts {
                if let Some(f) = field.strip_prefix('+') {
                    if f.is_empty()
                        || f.len() > 64
                        || !f
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"_-+.".contains(&b))
                        || features.iter().any(|s| s == f)
                    {
                        return Err("invalid frozen feature");
                    }
                    features.push(String::from(f));
                } else {
                    let (alias, dep) = field.split_once('=').ok_or("invalid frozen dependency")?;
                    let dep = dep
                        .parse::<usize>()
                        .map_err(|_| "invalid frozen dependency index")?;
                    if !ident(alias)
                        || alias == "cranos_hosted"
                        || !aliases.insert(alias)
                        || dep >= units.len()
                    {
                        return Err("invalid frozen dependency edge");
                    }
                    deps.push((String::from(alias), dep));
                }
                if features.len() + deps.len() > 32 {
                    return Err("too many frozen compiler arguments");
                }
            }
            units.push(Unit {
                name: name.into(),
                edition: edition.into(),
                path: path.into(),
                features,
                deps,
                settings: Settings::default(),
            });
        }
        let mut used = vec![false; units.len()];
        *used.last_mut().ok_or("empty frozen plan")? = true;
        for (i, unit) in units.iter().enumerate().rev() {
            if !used[i] {
                return Err("unreachable frozen crate");
            }
            for &(_, dep) in &unit.deps {
                used[dep] = true;
            }
        }
        Ok(Self { snapshot, units })
    }

    fn archive(&self, i: usize) -> String {
        format!("tmp/lib{}-{i}.rlib", self.units[i].name)
    }
    /// The ordinary single-file compiler also uses the same invocation builder.
    pub fn single(path: &str) -> Self {
        Self {
            snapshot: [0; 32],
            units: vec![Unit {
                name: "app".into(),
                edition: "2024".into(),
                path: path.into(),
                features: Vec::new(),
                deps: Vec::new(),
                settings: Settings::default(),
            }],
        }
    }

    pub fn invocations(&self, sandbox: bool) -> impl ExactSizeIterator<Item = Invocation> {
        (0..self.units.len()).map(move |i| self.invocation(i, sandbox))
    }

    pub fn output(sandbox: bool) -> &'static str {
        if sandbox {
            "tmp/libapp.rlib"
        } else {
            "tmp/libapp.a"
        }
    }

    fn invocation(&self, i: usize, sandbox: bool) -> Invocation {
        let root = i + 1 == self.units.len();
        let unit = &self.units[i];
        let output = if !root {
            self.archive(i)
        } else {
            Self::output(sandbox).into()
        };
        let mut args = vec![
            "/bin/rustc".into(),
            format!("--edition={}", unit.edition),
            if root && !sandbox {
                "--crate-type=staticlib".into()
            } else {
                "--crate-type=rlib".into()
            },
            format!("--crate-name={}", unit.name),
            "--target=/x86_64-unknown-cranos.json".into(),
            "-Zunstable-options".into(),
            "-Cpanic=abort".into(),
            "-Copt-level=2".into(),
            "--sysroot=/".into(),
            "-Lall=/lib/rustlib/x86_64-unknown-cranos/lib".into(),
        ];
        if !root {
            args.push(format!("-Cmetadata=unit{i}"));
        }
        if root && !sandbox {
            args.push("--extern=cranos_hosted".into());
        }
        if !unit.deps.is_empty() {
            args.push("-Ldependency=/tmp".into());
        }
        for (alias, dep) in &unit.deps {
            args.push(format!("--extern={alias}=/{}", self.archive(*dep)));
        }
        for feature in &unit.features {
            args.push(format!("--cfg=feature=\"{feature}\""));
        }
        args.extend(unit.settings.flags.iter().cloned());
        args.extend(["-o".into(), format!("/{output}"), format!("/{}", unit.path)]);
        Invocation {
            args,
            output,
            env: unit.settings.env.clone(),
        }
    }
}
