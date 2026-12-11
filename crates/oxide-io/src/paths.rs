//! Filesystem layout for Oxide.
//!
//! All mutable state lives under `~/.oxide`; source checkpoints are read from
//! the Hugging Face cache and never modified.

use std::path::{Path, PathBuf};

use crate::error::{IoError, Result};

/// Resolved Oxide paths.
#[derive(Debug, Clone)]
pub struct OxidePaths {
    /// `~/.oxide`
    pub home: PathBuf,
    /// `~/.oxide/models`
    pub models: PathBuf,
    /// `~/.oxide/cache`
    pub cache: PathBuf,
    /// `~/.oxide/logs`
    pub logs: PathBuf,
    /// `~/.cache/huggingface/hub`
    pub hf_cache: PathBuf,
}

impl OxidePaths {
    /// Resolves paths from `$HOME`, honouring `OXIDE_HOME` for tests.
    ///
    /// # Errors
    /// Returns [`IoError::Config`] when `$HOME` is unset.
    pub fn discover() -> Result<Self> {
        let home = if let Some(dir) = std::env::var_os("OXIDE_HOME") {
            PathBuf::from(dir)
        } else {
            let user_home = std::env::var_os("HOME")
                .ok_or_else(|| IoError::Config("HOME is not set".into()))?;
            PathBuf::from(user_home).join(".oxide")
        };
        let hf_cache = std::env::var_os("HF_HOME").map_or_else(
            || {
                std::env::var_os("HOME")
                    .map_or_else(
                        || PathBuf::from(".cache/huggingface"),
                        |h| PathBuf::from(h).join(".cache/huggingface"),
                    )
                    .join("hub")
            },
            |h| PathBuf::from(h).join("hub"),
        );

        Ok(Self {
            models: home.join("models"),
            cache: home.join("cache"),
            logs: home.join("logs"),
            home,
            hf_cache,
        })
    }

    /// Creates the directory tree if missing.
    ///
    /// # Errors
    /// Returns [`IoError`] if any directory cannot be created.
    pub fn ensure(&self) -> Result<()> {
        for dir in [&self.home, &self.models, &self.cache, &self.logs] {
            std::fs::create_dir_all(dir).map_err(|e| IoError::io(dir, e))?;
        }
        Ok(())
    }

    /// Per-model cache directory (calibration, routing statistics).
    #[must_use]
    pub fn model_cache(&self, model_hash: &str) -> PathBuf {
        self.cache.join("experts").join(model_hash)
    }

    /// Lists candidate model directories from the Oxide store and the HF cache.
    #[must_use]
    pub fn discover_models(&self) -> Vec<ModelEntry> {
        let mut found = Vec::new();
        collect_dirs(&self.models, &mut found, StoreKind::Oxide);
        collect_hf_snapshots(&self.hf_cache, &mut found);
        found.sort_by(|a, b| a.name.cmp(&b.name));
        found
    }
}

/// Where a checkpoint came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreKind {
    /// Repacked slabs under `~/.oxide/models`.
    Oxide,
    /// A snapshot under the Hugging Face cache.
    HuggingFace,
}

/// A discovered checkpoint directory.
#[derive(Debug, Clone)]
pub struct ModelEntry {
    pub name: String,
    pub path: PathBuf,
    pub kind: StoreKind,
    pub size: u64,
}

fn collect_dirs(dir: &Path, out: &mut Vec<ModelEntry>, kind: StoreKind) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let base = path
            .file_name()
            .map_or_else(|| "unknown".into(), |n| n.to_string_lossy().into_owned());
        // A top-level dir is a legacy model; otherwise treat it as a namespace.
        if path.join("config.json").is_file() {
            push_model(path, base, out, kind);
            continue;
        }
        let Ok(children) = std::fs::read_dir(&path) else {
            continue;
        };
        for child in children.flatten() {
            let child_path = child.path();
            if !child_path.is_dir() || !child_path.join("config.json").is_file() {
                continue;
            }
            let model = child_path
                .file_name()
                .map_or_else(|| "unknown".into(), |n| n.to_string_lossy().into_owned());
            push_model(child_path, format!("{base}/{model}"), out, kind);
        }
    }
}

/// Records one model directory under its `org/model` name.
fn push_model(path: PathBuf, name: String, out: &mut Vec<ModelEntry>, kind: StoreKind) {
    out.push(ModelEntry {
        name,
        size: dir_size(&path),
        path,
        kind,
    });
}

/// HF layout: `models--org--name/snapshots/<rev>/config.json`.
fn collect_hf_snapshots(hub: &Path, out: &mut Vec<ModelEntry>) {
    let Ok(models) = std::fs::read_dir(hub) else {
        return;
    };
    for model in models.flatten() {
        let snapshots = model.path().join("snapshots");
        let Ok(revisions) = std::fs::read_dir(&snapshots) else {
            continue;
        };
        for revision in revisions.flatten() {
            let path = revision.path();
            if !path.join("config.json").is_file() {
                continue;
            }
            let repo = model
                .file_name()
                .to_string_lossy()
                .replace("models--", "")
                .replace("--", "/");
            let rev = revision
                .file_name()
                .to_string_lossy()
                .chars()
                .take(8)
                .collect::<String>();
            out.push(ModelEntry {
                name: format!("{repo}@{rev}"),
                size: dir_size(&path),
                path,
                kind: StoreKind::HuggingFace,
            });
        }
    }
}

fn dir_size(path: &Path) -> u64 {
    let mut total = 0;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if let Ok(meta) = entry.metadata() {
                total += meta.len();
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_org_namespaced_models() {
        let root = std::env::temp_dir().join(format!("oxide-models-{}", std::process::id()));
        let model = root.join("qvonyx/Qwen4-35B-A3B-oxide");
        std::fs::create_dir_all(&model).unwrap();
        std::fs::write(model.join("config.json"), "{}").unwrap();
        let mut found = Vec::new();
        collect_dirs(&root, &mut found, StoreKind::Oxide);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "qvonyx/Qwen4-35B-A3B-oxide");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn honours_oxide_home() {
        let dir = std::env::temp_dir().join(format!("oxide-home-{}", std::process::id()));
        // SAFETY: single-threaded test process for this variable.
        unsafe { std::env::set_var("OXIDE_HOME", &dir) };
        let paths = OxidePaths::discover().unwrap();
        assert_eq!(paths.home, dir);
        assert_eq!(paths.models, dir.join("models"));
        unsafe { std::env::remove_var("OXIDE_HOME") };
    }
}
