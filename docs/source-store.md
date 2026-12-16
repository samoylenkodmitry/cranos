# Pinned source snapshots

A source store shares file contents across revisions. The publisher exports one Git commit and an explicit Cargo lockfile. It ignores the developer's working files. The snapshot contains the workspace under `cranos/`, the vendored packages under `vendor/` and a copy of the standard library lockfile under `rust-src.lock`. The file `snapshot.json` identifies the Git commit and rustc revision.

The publisher uses the installed rust-src manifest as a second input to Cargo. A workspace and its standard library can require different versions of a crate. A workspace-only export of revision `6458bf9` missed the `cfg-if` version required by the standard library. Both versions can coexist in the versioned vendor directory.

Cargo places packages in `vendor/crates/packages`. A package in a Git workspace can read files outside its own directory. Cargo omits those files during vendoring. The workspace declares these inputs under `[workspace.metadata.cranos.git-inputs]` in `Cargo.toml`. Each key selects one Git package. Each path starts at that package's manifest directory. The publisher copies regular data files from the locked Git revision and preserves their relative locations within `vendor/`. It rejects links and conflicting contents.

The application build needs these inputs even when Cargo metadata succeeds. Cranpose reads a guide during its build. A second package embeds shared chat assets. CI restores a snapshot into an empty directory and runs `scripts/build_user.sh` with an empty Cargo home in offline mode. Earlier snapshots without these declarations can still build the default kernel. They may lack application inputs.

## Publish and restore

The host needs a nightly compiler with rust-src. A publisher can fetch missing packages. The following example uses cached packages. The caller supplies an existing lockfile for a revision without a committed one. A tracked lockfile takes precedence and a conflicting input fails.

```sh
set -e
channel=nightly-2026-10-03
store=$(mktemp -d)
export CARGO_NET_OFFLINE=true
pin=$(python3 -B scripts/pack_source_store.py "$store" --toolchain "$channel" --lockfile Cargo.lock)
cargo +"$channel" run --offline -p cranos-runtime --example unpack_source_store -- "$store" "$pin"
cargo +"$channel" run --offline -p cranos-runtime --example unpack_source_store -- "$store" "$pin" "$store/tree"
cd "$store/tree/cranos"
export CARGO_HOME="$(mktemp -d)"
cargo +"$channel" metadata --all-features --frozen --format-version 1 >/dev/null
cargo +"$channel" build --frozen --release -p cranos-runtime
```

The caller keeps the pin outside the store and selects it explicitly on each restore. A digest verifies bytes relative to that pin. The publisher prints a pin only after it has checked every object. A failed export can leave unreferenced objects. It cannot replace a prior object with different bytes. The reader needs a new destination under a trusted parent. It stages a complete tree before publishing it. A failed read leaves the destination absent.

Rust metadata can contain both the canonical vendor path and the literal Cargo directory with `..`. These flags gave matching release archives for the same host target across two checkout locations with the example layout.

```sh
export RUSTFLAGS="--remap-path-prefix=$PWD=/cranos --remap-path-prefix=$(cd ../vendor && pwd -P)=/vendor --remap-path-prefix=$PWD/../vendor=/vendor"
cargo +"$channel" build --release --frozen -p cranos-runtime
```

## Format and limits

Each regular file occupies `objects/<lowercase SHA-256>`. The index is another object. Its digest is the snapshot pin. It contains UTF-8 records in strict path order. A record contains the digest, octal mode, decimal byte count and relative path. One space separates fields. A newline ends each record. A path can contain spaces. Directories are implicit. The format accepts only modes 644 and 755. It excludes symlinks. The index limit is 16 MiB and 65,536 files. The host extractor limits each file to 128 MiB and the total output to 4 GiB.

The runtime reader checks each payload again before use. A worker can receive a selection of read-only files through `Index::grant`. A selection must fit the existing workspace quota. Cancellation discards the partial workspace. The host checkout uses the same reader for the complete tree.

The [build volume](build-volume.md) holds compiled target libraries separately. This source store supplies build inputs. The native compiler still needs a storage backend and build isolation before it can consume an arbitrary workspace on CranOS. The [roadmap](https://github.com/samoylenkodmitry/cranos/issues/173) tracks those gates.
