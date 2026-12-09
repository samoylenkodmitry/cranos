use std::env;
use std::fs;
use std::path::PathBuf;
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

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut prepends: Vec<PathBuf> = Vec::new();
    let mut overrides = naga::back::PipelineConstants::default();
    let mut out_dir: Option<PathBuf> = None;
    let mut input: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--prepend" => {
                i += 1;
                prepends.push(PathBuf::from(&args[i]));
            }
            "--override" => {
                i += 1;
                let spec = &args[i];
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
                i += 1;
                out_dir = Some(PathBuf::from(&args[i]));
            }
            path => input = Some(PathBuf::from(path)),
        }
        i += 1;
    }
    let (Some(input), Some(out_dir)) = (input, out_dir) else {
        eprintln!("usage: wgsl2spv [--prepend file.wgsl]... [--override K=V]... --out-dir DIR input.wgsl");
        process::exit(2);
    };

    let mut source = String::new();
    for p in &prepends {
        source.push_str(&fs::read_to_string(p).unwrap_or_else(|e| {
            eprintln!("error: read {}: {e}", p.display());
            process::exit(1);
        }));
        source.push('\n');
    }
    source.push_str(&fs::read_to_string(&input).unwrap_or_else(|e| {
        eprintln!("error: read {}: {e}", input.display());
        process::exit(1);
    }));

    let module = wgsl::parse_str(&source).unwrap_or_else(|e| {
        eprintln!("wgsl parse error in {}: {}", input.display(), e.emit_to_string(&source));
        process::exit(1);
    });
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| {
            eprintln!("wgsl validation error in {}: {}", input.display(), e.emit_to_string(&source));
            process::exit(1);
        });

    fs::create_dir_all(&out_dir).expect("create out_dir");
    let opts = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::LABEL_VARYINGS,
        ..spv::Options::default()
    };

    for ep in &module.entry_points {
        let (eff_mod, eff_info) = naga::back::pipeline_constants::process_overrides(
            &module,
            &info,
            Some((ep.stage, ep.name.as_str())),
            &overrides,
        )
        .unwrap_or_else(|e| {
            eprintln!("override eval error ({}:{}): {e:?}", input.display(), ep.name);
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
        let spv_path = out_dir.join(format!("{}__{}.spv", st, ep.name));
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(&spv_path, &bytes).expect("write spv");
        println!("{st}\t{}\t{}", ep.name, spv_path.display());
    }
}
