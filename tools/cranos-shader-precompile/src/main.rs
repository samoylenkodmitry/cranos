#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use cranos_shader_precompile::{
    NakCompileConfig, PinnedNakProcess, build_bundle_rust_with_external, build_framework_bundle,
    compile_bundles_to_crnp_v2, compile_manifest_to_crnp_v2, resolve_compiler_id,
};
use cranpose_shader_precompile::{PrecompileTarget, ShaderModuleBundle};

struct CliArgs {
    sm: u32,
    nak_bin: PathBuf,
    compiler_id: Option<String>,
    manifest: Option<PathBuf>,
    include_framework: bool,
    extra_wgsl: Vec<(String, PathBuf)>,
    pack_out: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    emit_rs_dir: Option<PathBuf>,
    repo_root: PathBuf,
}

fn default_repo_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or(manifest_dir)
}

fn parse_args() -> Result<CliArgs, String> {
    let mut sm = 75u32;
    let mut nak_bin = PinnedNakProcess::default_binary_path();
    let mut compiler_id: Option<String> = None;
    let mut manifest: Option<PathBuf> = None;
    let mut include_framework = true;
    let mut extra_wgsl: Vec<(String, PathBuf)> = Vec::new();
    let mut pack_out: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut emit_rs_dir: Option<PathBuf> = None;
    let mut repo_root = default_repo_root();

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--sm" => {
                let val = args.next().ok_or("--sm expects an integer")?;
                sm = val
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --sm `{val}`: {e}"))?;
            }
            "--nak" => {
                nak_bin = PathBuf::from(args.next().ok_or("--nak expects a path")?);
            }
            "--compiler-id" => {
                compiler_id = Some(args.next().ok_or("--compiler-id expects a value")?);
            }
            "--manifest" => {
                manifest = Some(PathBuf::from(
                    args.next().ok_or("--manifest expects a path")?,
                ));
            }
            "--no-framework" => {
                include_framework = false;
            }
            "--wgsl" => {
                let spec = args.next().ok_or("--wgsl expects NAME=PATH")?;
                let (name, path) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("--wgsl expects NAME=PATH, got `{spec}`"))?;
                extra_wgsl.push((name.to_owned(), PathBuf::from(path)));
            }
            "--pack" => {
                pack_out = Some(PathBuf::from(args.next().ok_or("--pack expects a path")?));
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(args.next().ok_or("--out-dir expects a dir")?));
            }
            "--emit-rs" => {
                emit_rs_dir = Some(PathBuf::from(args.next().ok_or("--emit-rs expects a dir")?));
            }
            "--repo-root" => {
                repo_root = PathBuf::from(args.next().ok_or("--repo-root expects a dir")?);
            }
            "--help" | "-h" => {
                eprintln!(
                    "usage: cranos-shader-precompile [--sm 75] [--nak PATH] [--compiler-id HEX] \
                     [--manifest PATH] [--no-framework] [--wgsl NAME=PATH]... \
                     [--pack OUT.CRNP] [--out-dir DIR] [--emit-rs DIR] [--repo-root DIR]"
                );
                process::exit(0);
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }

    Ok(CliArgs {
        sm,
        nak_bin,
        compiler_id,
        manifest,
        include_framework,
        extra_wgsl,
        pack_out,
        out_dir,
        emit_rs_dir,
        repo_root,
    })
}

fn run() -> Result<(), String> {
    let cli = parse_args()?;
    let compiler_id = resolve_compiler_id(
        cli.compiler_id.as_deref(),
        Some(cli.nak_bin.as_path()),
        &cli.repo_root,
    )?;
    let config = NakCompileConfig {
        sm: cli.sm,
        compiler_id,
        out_dir: cli.out_dir.clone(),
    };
    let scratch_dir = env::temp_dir().join(format!("cranos-shader-precompile-{}", process::id()));
    let mut backend = PinnedNakProcess::new(&cli.nak_bin, &scratch_dir);

    let (pack, summary) = if let Some(ref manifest_path) = cli.manifest {
        if !cli.extra_wgsl.is_empty() {
            return Err(String::from("--wgsl cannot be combined with --manifest"));
        }
        compile_manifest_to_crnp_v2(manifest_path, cli.include_framework, &config, &mut backend)?
    } else {
        let mut bundle = if cli.include_framework {
            build_framework_bundle(true)
        } else {
            ShaderModuleBundle::new("cranos_custom").with_target(PrecompileTarget::External)
        };
        for (name, path) in &cli.extra_wgsl {
            let src = fs::read_to_string(path)
                .map_err(|err| format!("read WGSL `{}` failed: {err}", path.display()))?;
            bundle.add(name, src);
        }
        if let Some(ref rs_dir) = cli.emit_rs_dir {
            let report = build_bundle_rust_with_external(&bundle, rs_dir, &config, &mut backend)?;
            println!(
                "EMIT_RS path={} modules={} stages={}",
                report.generated_rs.display(),
                report.module_count,
                report.stage_count
            );
        }
        compile_bundles_to_crnp_v2(&[&bundle], None, &config, &mut backend)?
    };

    if let Some(ref pack_path) = cli.pack_out {
        if let Some(parent) = pack_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|err| format!("create parent dir `{}` failed: {err}", parent.display()))?;
        }
        fs::write(pack_path, &pack)
            .map_err(|err| format!("write `{}` failed: {err}", pack_path.display()))?;
    }

    let _ = fs::remove_dir_all(&scratch_dir);
    println!(
        "TOTAL sm_{}: stages={} unique_blobs={} crnp_v2_bytes={} spills={} compiler_id={:#018x}",
        summary.sm,
        summary.stage_count,
        summary.unique_blobs,
        summary.crnp_bytes,
        summary.total_spills,
        summary.compiler_id
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
