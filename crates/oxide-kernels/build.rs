//! Build-time compilation of `metal/**/*.metal` into a single `default.metallib`.
//!
//! Shader sources are the source of truth for kernel signatures; the digest that
//! lands in `kernels.lock` is derived from the exact bytes compiled here, so a
//! stale archive can never be paired with a stale manifest.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../../metal");
    println!("cargo:rerun-if-changed=build.rs");

    let sources = match collect(&workspace_metal_dir()) {
        Ok(sources) => sources,
        Err(reason) => {
            println!("cargo:warning=metal sources unavailable: {reason}");
            write_stub(&format!("// unavailable: {reason}"));
            return;
        }
    };

    for source in &sources {
        println!("cargo:rerun-if-changed={}", source.display());
    }
    if sources.is_empty() {
        write_stub("// no sources");
        return;
    }

    let digest = digest_of(&sources);
    println!("cargo:rustc-env=OXIDE_KERNEL_DIGEST={digest:016x}");

    match compile(&sources) {
        Ok(metallib) => {
            println!("cargo:rustc-env=OXIDE_METALLIB={}", metallib.display());
            let len = std::fs::metadata(&metallib).map_or(0, |m| m.len());
            println!(
                "cargo:warning=compiled {} shader(s) to {} bytes",
                sources.len(),
                len
            );
            write_include(Some(&metallib));
        }
        Err(reason) => {
            // Shader compilation needs the full Xcode toolchain. A machine without
            // it can still build and test everything that does not touch the GPU.
            println!("cargo:warning=metal compilation skipped: {reason}");
            write_include(None);
        }
    }

    write_digest(digest, &sources);
}

fn workspace_metal_dir() -> PathBuf {
    // CARGO_MANIFEST_DIR is <workspace>/crates/oxide-kernels.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../metal")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../metal"))
}

fn collect(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    walk(dir, &mut found)?;
    found.sort();
    Ok(found)
}

fn walk(dir: &Path, found: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.is_dir() {
            walk(&path, found)?;
        } else if path.extension().is_some_and(|ext| ext == "metal") {
            found.push(path);
        }
    }
    Ok(())
}

fn out_dir() -> PathBuf {
    PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR is set by cargo"))
}

fn compile(sources: &[PathBuf]) -> Result<PathBuf, String> {
    let out = out_dir();
    let mut air = Vec::with_capacity(sources.len());

    for source in sources {
        let stem = source.file_stem().map_or_else(
            || "kernel".into(),
            |s| s.to_string_lossy().replace('.', "_"),
        );
        let target = out.join(format!("{stem}.air"));
        let output = Command::new("xcrun")
            .args(["-sdk", "macosx", "metal", "-c", "-O2"])
            .arg(source)
            .arg("-o")
            .arg(&target)
            .output()
            .map_err(|e| format!("xcrun: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "{}: {}",
                source.display(),
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        air.push(target);
    }

    let metallib = out.join("default.metallib");
    let mut cmd = Command::new("xcrun");
    cmd.args(["-sdk", "macosx", "metallib", "-o"]);
    cmd.arg(&metallib);
    for file in &air {
        cmd.arg(file);
    }
    let output = cmd.output().map_err(|e| format!("xcrun metallib: {e}"))?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
    }
    Ok(metallib)
}

/// FNV-1a over the sorted source bytes. Duplicated in `xtask` so the lockfile can
/// be verified without building the crate.
fn digest_of(sources: &[PathBuf]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for source in sources {
        let Ok(bytes) = std::fs::read(source) else {
            continue;
        };
        for byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x1000_0000_01b3);
        }
    }
    hash
}

fn write_include(metallib: Option<&Path>) {
    let path = out_dir().join("metallib.rs");
    let body = match metallib {
        Some(path) => format!(
            "/// Compiled from `metal/**` at build time.\npub static METALLIB: Option<&[u8]> = Some(include_bytes!({:?}));\n",
            path.to_string_lossy()
        ),
        None => "/// Shader compilation was unavailable on the build machine.\npub static METALLIB: Option<&[u8]> = None;\n".to_string(),
    };
    std::fs::write(path, body).expect("write metallib.rs");
}

fn write_digest(digest: u64, sources: &[PathBuf]) {
    let mut body = format!("# generated by oxide-kernels/build.rs\n[{digest:016x}]\n");
    for source in sources {
        body.push_str(&source.display().to_string());
        body.push('\n');
    }
    let _ = std::fs::write(out_dir().join("sources.txt"), body);
}

fn write_stub(reason: &str) {
    println!("cargo:rustc-env=OXIDE_KERNEL_DIGEST=0000000000000000");
    let path = out_dir().join("metallib.rs");
    let body = format!("/// {reason}\npub static METALLIB: Option<&[u8]> = None;\n");
    std::fs::write(path, body).expect("write metallib.rs");
}
