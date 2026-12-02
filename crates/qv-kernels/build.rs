use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

fn collect_files_with_ext(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_files_with_ext(&path, ext, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some(ext) {
            out.push(path);
        }
    }
}

fn mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn newest_mtime_in_dir(dir: &Path) -> Option<SystemTime> {
    let mut files = Vec::new();
    collect_files_with_ext(dir, "h", &mut files);
    collect_files_with_ext(dir, "hpp", &mut files);
    collect_files_with_ext(dir, "metal", &mut files);
    files.into_iter().filter_map(|p| mtime(&p)).max()
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf();
    let kernels_root = repo_root.join("kernels");

    println!("cargo:rerun-if-changed={}", kernels_root.join("include").display());
    println!(
        "cargo:rerun-if-changed={}",
        kernels_root.join("backends/metal/kernels").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        kernels_root.join("backends/metal/runtime/qv_metal_bridge.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        kernels_root.join("backends/metal/runtime/qv_metal_bridge.mm").display()
    );

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let air_dir = out_dir.join("air");
    fs::create_dir_all(&air_dir).expect("failed to create $OUT_DIR/air");

    let metal_kernels_dir = kernels_root.join("backends/metal/kernels");
    let mut metal_sources = Vec::new();
    collect_files_with_ext(&metal_kernels_dir, "metal", &mut metal_sources);
    assert!(
        !metal_sources.is_empty(),
        "no .metal sources found in {}",
        metal_kernels_dir.display()
    );

    let header_mtime = [
        newest_mtime_in_dir(&kernels_root.join("include")),
        newest_mtime_in_dir(&metal_kernels_dir.join("common")),
    ]
    .into_iter()
    .flatten()
    .max();

    struct CompileJob {
        src: PathBuf,
        air: PathBuf,
        is_ggml: bool,
    }

    let mut jobs = Vec::with_capacity(metal_sources.len());
    let mut air_paths = Vec::with_capacity(metal_sources.len());

    for src in &metal_sources {
        let rel = src
            .strip_prefix(&metal_kernels_dir)
            .expect("strip_prefix")
            .to_string_lossy();
        let is_ggml = rel.contains("ggml_");
        let safe_stem = rel
            .strip_suffix(".metal")
            .unwrap_or(&rel)
            .replace(['/', '\\'], "__");
        let prefix = if is_ggml { "ggml" } else { "qcm" };
        let air = air_dir.join(format!("{prefix}_{safe_stem}.air"));
        air_paths.push(air.clone());

        let needs_rebuild = match (mtime(&air), mtime(src), header_mtime) {
            (Some(air_t), Some(src_t), Some(hdr_t)) => src_t > air_t || hdr_t > air_t,
            (Some(air_t), Some(src_t), None) => src_t > air_t,
            _ => true,
        };
        if needs_rebuild {
            jobs.push(CompileJob {
                src: src.clone(),
                air,
                is_ggml,
            });
        }
    }

    if !jobs.is_empty() {
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .min(jobs.len());
        let next_idx = AtomicUsize::new(0);
        let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());

        let include_metal = kernels_root.join("include/metal");
        let include_common = metal_kernels_dir.join("common");
        let include_ggml = kernels_root.join("include/ggml");

        std::thread::scope(|s| {
            for _ in 0..n_workers {
                s.spawn(|| {
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= jobs.len() {
                            break;
                        }
                        let job = &jobs[idx];
                        let mut cmd = Command::new("xcrun");
                        cmd.args(["--sdk", "macosx", "metal", "-std=metal3.1"]);
                        cmd.args(["-Wno-unused-variable", "-Wno-sometimes-uninitialized"]);
                        if job.is_ggml {
                            cmd.args(["-O3", "-DGGML_METAL_HAS_BF16", "-I"]);
                            cmd.arg(&include_ggml);
                        } else {
                            cmd.args(["-O2", "-I"]);
                            cmd.arg(&include_metal);
                            cmd.arg("-I");
                            cmd.arg(&include_common);
                        }
                        cmd.arg("-c").arg(&job.src).arg("-o").arg(&job.air);

                        let output = cmd
                            .output()
                            .expect("failed to invoke `xcrun --sdk macosx metal`");
                        if !output.status.success() {
                            let stderr = String::from_utf8_lossy(&output.stderr);
                            errors.lock().unwrap().push(format!(
                                "Metal compile failed for {}:\n{}",
                                job.src.display(),
                                stderr
                            ));
                        }
                    }
                });
            }
        });

        let errs = errors.into_inner().unwrap();
        if !errs.is_empty() {
            panic!("{}", errs.join("\n\n"));
        }
    }

    let metallib_path = out_dir.join("quixivoice.metallib");
    let newest_air = air_paths.iter().filter_map(|p| mtime(p)).max();
    let need_link = match (mtime(&metallib_path), newest_air) {
        (Some(lib_t), Some(air_t)) => air_t > lib_t || !jobs.is_empty(),
        _ => true,
    };

    if need_link {
        let mut link = Command::new("xcrun");
        link.args(["--sdk", "macosx", "metallib"]);
        for air in &air_paths {
            link.arg(air);
        }
        link.arg("-o").arg(&metallib_path);
        let output = link
            .output()
            .expect("failed to invoke `xcrun --sdk macosx metallib`");
        if !output.status.success() {
            panic!(
                "metallib link failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    // Compile the Objective-C++ runtime bridge
    cc::Build::new()
        .cpp(true)
        .file(kernels_root.join("backends/metal/runtime/qv_metal_bridge.mm"))
        .include(kernels_root.join("backends/metal/runtime"))
        .include(kernels_root.join("include/ggml"))
        .include(metal_kernels_dir.join("common"))
        .flag("-std=c++17")
        .flag("-fobjc-arc")
        .flag("-O3")
        .flag("-Wno-unused-parameter")
        .compile("qv_metal_bridge");

    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
}
