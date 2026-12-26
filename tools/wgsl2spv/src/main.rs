#![forbid(unsafe_code)]

use std::env;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process;

use naga::back::spv;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::ShaderStage;

fn stage_tag(stage: ShaderStage) -> &'static str {
    match stage {
        ShaderStage::Vertex => "vs",
        ShaderStage::Fragment => "fs",
        ShaderStage::Compute => "cs",
        ShaderStage::Task => "task",
        ShaderStage::Mesh => "mesh",
        _ => "other",
    }
}

fn read_into(path: &Path, out: &mut String) {
    let mut file = File::open(path).unwrap_or_else(|e| {
        eprintln!("error: read {}: {e}", path.display());
        process::exit(1);
    });
    file.read_to_string(out).unwrap_or_else(|e| {
        eprintln!("error: read {}: {e}", path.display());
        process::exit(1);
    });
}

fn main() {
    let mut args = env::args().skip(1);
    let mut prepends: Vec<PathBuf> = Vec::new();
    let mut overrides = naga::back::PipelineConstants::default();
    let mut out_dir: Option<PathBuf> = None;
    let mut input: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--prepend" => {
                let Some(path) = args.next() else {
                    eprintln!("error: --prepend expects a path argument");
                    process::exit(2);
                };
                prepends.push(PathBuf::from(path));
            }
            "--override" => {
                let Some(spec) = args.next() else {
                    eprintln!("error: --override expects KEY=VALUE");
                    process::exit(2);
                };
                let Some((k, v)) = spec.split_once('=') else {
                    eprintln!("error: --override expects KEY=VALUE, got {spec}");
                    process::exit(2);
                };
                let parsed: f64 = v.parse().unwrap_or_else(|e| {
                    eprintln!("error: bad --override value '{spec}': {e}");
                    process::exit(2);
                });
                overrides.insert(k.to_string(), parsed);
            }
            "--out-dir" => {
                let Some(dir) = args.next() else {
                    eprintln!("error: --out-dir expects a directory argument");
                    process::exit(2);
                };
                out_dir = Some(PathBuf::from(dir));
            }
            _ => input = Some(PathBuf::from(arg)),
        }
    }
    let (Some(input), Some(out_dir)) = (input, out_dir) else {
        eprintln!(
            "usage: wgsl2spv [--prepend file.wgsl]... [--override K=V]... --out-dir DIR input.wgsl"
        );
        process::exit(2);
    };

    let mut total_bytes = fs::metadata(&input).map_or(0, |m| m.len() as usize);
    for p in &prepends {
        total_bytes =
            total_bytes.saturating_add(fs::metadata(p).map_or(0, |m| m.len() as usize) + 1);
    }
    let mut source = String::with_capacity(total_bytes);
    for p in &prepends {
        read_into(p, &mut source);
        source.push('\n');
    }
    read_into(&input, &mut source);

    let module = wgsl::parse_str(&source).unwrap_or_else(|e| {
        eprintln!(
            "wgsl parse error in {}: {}",
            input.display(),
            e.emit_to_string(&source)
        );
        process::exit(1);
    });
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| {
            eprintln!(
                "wgsl validation error in {}: {}",
                input.display(),
                e.emit_to_string(&source)
            );
            process::exit(1);
        });

    fs::create_dir_all(&out_dir).expect("create out_dir");
    let opts = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::LABEL_VARYINGS,
        ..spv::Options::default()
    };

    let mut spv_bytes: Vec<u8> = Vec::new();
    let mut spv_path = PathBuf::new();
    let mut file_name = String::new();
    for ep in &module.entry_points {
        let (eff_mod, eff_info) = naga::back::pipeline_constants::process_overrides(
            &module,
            &info,
            Some((ep.stage, ep.name.as_str())),
            &overrides,
        )
        .unwrap_or_else(|e| {
            eprintln!(
                "override eval error ({}:{}): {e:?}",
                input.display(),
                ep.name
            );
            process::exit(1);
        });
        let pipe = spv::PipelineOptions {
            shader_stage: ep.stage,
            entry_point: ep.name.clone(),
        };
        let words = spv::write_vec(&eff_mod, &eff_info, &opts, Some(&pipe)).unwrap_or_else(|e| {
            eprintln!("spv emit error ({}:{}): {e:?}", input.display(), ep.name);
            process::exit(1);
        });
        let st = stage_tag(ep.stage);
        file_name.clear();
        file_name.push_str(st);
        file_name.push_str("__");
        file_name.push_str(&ep.name);
        file_name.push_str(".spv");
        spv_path.clone_from(&out_dir);
        spv_path.push(&file_name);

        spv_bytes.clear();
        let need = words.len() * 4;
        if spv_bytes.capacity() < need {
            spv_bytes.reserve(need - spv_bytes.len());
        }
        for w in words {
            spv_bytes.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(&spv_path, &spv_bytes).expect("write spv");
        println!("{st}\t{}\t{}", ep.name, spv_path.display());
    }
}
