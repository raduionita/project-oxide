//! Filesystem layout for Oxide.
//!
//! All mutable state lives under `~/.oxide`; source checkpoints are read from
//! the Hugging Face cache and never modified.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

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
    /// `~/.oxide/chats`
    pub chats: PathBuf,
    /// `~/.oxide/run`
    pub run: PathBuf,
    /// `~/.oxide/settings.json`
    pub settings: PathBuf,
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
            chats: home.join("chats"),
            run: home.join("run"),
            settings: home.join("settings.json"),
            home,
            hf_cache,
        })
    }

    /// Creates the directory tree if missing.
    ///
    /// # Errors
    /// Returns [`IoError`] if any directory cannot be created.
    pub fn ensure(&self) -> Result<()> {
        for dir in [
            &self.home,
            &self.models,
            &self.cache,
            &self.logs,
            &self.chats,
            &self.run,
        ] {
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
        dedupe_paths(&mut found);
        found
    }

    /// Lists HF checkpoints plus draft and adapter snapshots that lack a model config.
    #[must_use]
    pub fn discover_artifacts(&self) -> Vec<ModelEntry> {
        let mut found = Vec::new();
        collect_dirs(&self.models, &mut found, StoreKind::Oxide);
        collect_any_hf_snapshots(&self.hf_cache, &mut found);
        found.sort_by(|a, b| a.name.cmp(&b.name));
        dedupe_paths(&mut found);
        found
    }

    /// Resolves a model query: an explicit path, exact name, repo id or a unique
    /// case-insensitive match.
    ///
    /// # Errors
    /// Returns [`ModelLookupError`] when nothing matches or the query is ambiguous.
    pub fn resolve_model(
        &self,
        query: &str,
    ) -> std::result::Result<ResolvedModel, ModelLookupError> {
        resolve_entry(&self.discover_models(), query)
    }

    /// Resolves a draft checkpoint or adapter query, including cached HF repos
    /// that only ship adapter or draft metadata.
    ///
    /// # Errors
    /// Returns [`ModelLookupError`] when nothing matches or the query is ambiguous.
    pub fn resolve_artifact(
        &self,
        query: &str,
    ) -> std::result::Result<ResolvedModel, ModelLookupError> {
        resolve_entry(&self.discover_artifacts(), query)
    }
}

fn resolve_entry(
    entries: &[ModelEntry],
    query: &str,
) -> std::result::Result<ResolvedModel, ModelLookupError> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err(ModelLookupError::NotFound {
            query: query.to_string(),
            available: entries.iter().map(|entry| entry.name.clone()).collect(),
        });
    }
    let explicit = Path::new(trimmed);
    if explicit.exists() {
        return Ok(ResolvedModel::from_path(explicit, None));
    }
    let exact: Vec<&ModelEntry> = entries
        .iter()
        .filter(|entry| {
            entry.name == trimmed
                || entry.repo_id.as_deref() == Some(trimmed)
                || entry.path.to_string_lossy() == trimmed
        })
        .collect();
    if exact.len() == 1 {
        return Ok(ResolvedModel::from_entry(exact[0]));
    }
    if exact.len() > 1 {
        return Err(ModelLookupError::Ambiguous {
            query: trimmed.to_string(),
            candidates: exact.iter().map(|entry| entry.name.clone()).collect(),
        });
    }
    let needle = trimmed.to_lowercase();
    let matches: Vec<&ModelEntry> = entries
        .iter()
        .filter(|entry| {
            entry.name.to_lowercase() == needle
                || entry
                    .repo_id
                    .as_deref()
                    .is_some_and(|repo| repo.to_lowercase() == needle)
                || entry
                    .path
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().to_lowercase() == needle)
        })
        .collect();
    if matches.len() == 1 {
        return Ok(ResolvedModel::from_entry(matches[0]));
    }
    if matches.len() > 1 {
        let mut candidates: Vec<String> = matches.iter().map(|entry| entry.name.clone()).collect();
        candidates.sort();
        return Err(ModelLookupError::Ambiguous {
            query: trimmed.to_string(),
            candidates,
        });
    }
    Err(ModelLookupError::NotFound {
        query: trimmed.to_string(),
        available: entries.iter().map(|entry| entry.name.clone()).collect(),
    })
}

/// A model query resolved to a loadable path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    pub name: String,
    pub path: PathBuf,
    pub repo_id: Option<String>,
    pub revision: Option<String>,
    pub kind: Option<StoreKind>,
}

impl ResolvedModel {
    fn from_entry(entry: &ModelEntry) -> Self {
        Self {
            name: entry.name.clone(),
            path: entry.path.clone(),
            repo_id: entry.repo_id.clone(),
            revision: entry.revision.clone(),
            kind: Some(entry.kind),
        }
    }

    fn from_path(path: &Path, kind: Option<StoreKind>) -> Self {
        let name = path.file_name().map_or_else(
            || path.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );
        Self {
            name,
            path: path.to_path_buf(),
            repo_id: None,
            revision: None,
            kind,
        }
    }
}

/// Why a model query could not be resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelLookupError {
    /// Nothing matched the query.
    NotFound {
        query: String,
        available: Vec<String>,
    },
    /// More than one model matched.
    Ambiguous {
        query: String,
        candidates: Vec<String>,
    },
}

impl fmt::Display for ModelLookupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound { query, available } => {
                write!(f, "no model matches `{query}`")?;
                if available.is_empty() {
                    write!(f, "; no models are installed")
                } else {
                    write!(f, "; available: {}", available.join(", "))
                }
            }
            Self::Ambiguous { query, candidates } => {
                write!(
                    f,
                    "`{query}` is ambiguous; choose one of: {}",
                    candidates.join(", ")
                )
            }
        }
    }
}

impl std::error::Error for ModelLookupError {}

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
    pub repo_id: Option<String>,
    pub revision: Option<String>,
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
        if has_model_files(&path) {
            push_model(path, base, out, kind);
            continue;
        }
        let Ok(children) = std::fs::read_dir(&path) else {
            continue;
        };
        for child in children.flatten() {
            let child_path = child.path();
            if !child_path.is_dir() || !has_model_files(&child_path) {
                continue;
            }
            let model = child_path
                .file_name()
                .map_or_else(|| "unknown".into(), |n| n.to_string_lossy().into_owned());
            push_model(child_path, format!("{base}/{model}"), out, kind);
        }
    }
}

fn has_model_files(path: &Path) -> bool {
    path.join("config.json").is_file() || crate::gguf::is_gguf_path(path)
}

/// Records one model directory under its `org/model` name.
fn push_model(path: PathBuf, name: String, out: &mut Vec<ModelEntry>, kind: StoreKind) {
    out.push(ModelEntry {
        name,
        size: dir_size(&path),
        path,
        kind,
        repo_id: None,
        revision: None,
    });
}

/// HF layout: `models--org--name/snapshots/<rev>/config.json`.
fn collect_hf_snapshots(hub: &Path, out: &mut Vec<ModelEntry>) {
    collect_snapshots(hub, out, false);
}

/// HF snapshots that also include adapters or draft checkpoints.
fn collect_any_hf_snapshots(hub: &Path, out: &mut Vec<ModelEntry>) {
    collect_snapshots(hub, out, true);
}

fn collect_snapshots(hub: &Path, out: &mut Vec<ModelEntry>, any_artifact: bool) {
    let Ok(models) = std::fs::read_dir(hub) else {
        return;
    };
    let mut newest: BTreeMap<String, ((bool, SystemTime), ModelEntry)> = BTreeMap::new();
    for model in models.flatten() {
        let model_dir = model.path();
        let snapshots = model_dir.join("snapshots");
        let Ok(revisions) = std::fs::read_dir(&snapshots) else {
            continue;
        };
        let raw_name = model.file_name().to_string_lossy().into_owned();
        let repo = raw_name
            .strip_prefix("models--")
            .unwrap_or(&raw_name)
            .replacen("--", "/", 1);
        let pinned = std::fs::read_to_string(model_dir.join("refs/main"))
            .ok()
            .map(|text| text.trim().to_string())
            .filter(|text| !text.is_empty());
        for revision in revisions.flatten() {
            let path = revision.path();
            if !path.is_dir() {
                continue;
            }
            let is_artifact = has_model_files(&path)
                || path.join("adapter_config.json").is_file()
                || path.join("dflash_config.json").is_file();
            let keep = if any_artifact {
                is_artifact
            } else {
                has_model_files(&path)
            };
            if !keep {
                continue;
            }
            let full_rev = revision.file_name().to_string_lossy().into_owned();
            let stamp = snapshot_stamp(&path);
            let preferred = pinned.as_deref() == Some(full_rev.as_str());
            let rank = (preferred, stamp);
            let short: String = full_rev.chars().take(8).collect();
            let entry = ModelEntry {
                name: format!("{repo}@{short}"),
                size: dir_size(&path),
                path,
                kind: StoreKind::HuggingFace,
                repo_id: Some(repo.clone()),
                revision: Some(full_rev),
            };
            if newest.get(&repo).is_none_or(|(best, _)| rank > *best) {
                newest.insert(repo.clone(), (rank, entry));
            }
        }
    }
    out.extend(newest.into_values().map(|(_, entry)| entry));
}

/// Rank a snapshot by the pinned ref or its newest write.
fn snapshot_stamp(path: &Path) -> SystemTime {
    let mut files = vec![path.join("config.json")];
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                files.push(p);
            }
        }
    }
    files
        .into_iter()
        .filter_map(|file| std::fs::metadata(file).ok()?.modified().ok())
        .max()
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn dedupe_paths(entries: &mut Vec<ModelEntry>) {
    let mut seen = std::collections::BTreeSet::new();
    entries.retain(|entry| {
        let key = std::fs::canonicalize(&entry.path).unwrap_or_else(|_| entry.path.clone());
        seen.insert(key)
    });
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
    fn discovers_gguf_snapshots_in_variant_directories() {
        let hub = std::env::temp_dir().join(format!("oxide-hf-gguf-{}", std::process::id()));
        let snapshot = hub
            .join("models--org--model-GGUF/snapshots/abc123")
            .join("UD-Q4_K_M");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(hub.join("models--org--model-GGUF/refs")).unwrap();
        std::fs::write(hub.join("models--org--model-GGUF/refs/main"), "abc123").unwrap();
        std::fs::write(snapshot.join("model-00001-of-00002.gguf"), b"x").unwrap();
        std::fs::write(snapshot.join("model-00002-of-00002.gguf"), b"x").unwrap();
        let mut found = Vec::new();
        collect_snapshots(&hub, &mut found, false);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].repo_id.as_deref(), Some("org/model-GGUF"));
        let resolved = resolve_entry(&found, "org/model-GGUF").unwrap();
        assert_eq!(
            resolved.path,
            hub.join("models--org--model-GGUF/snapshots/abc123")
        );
        let _ = std::fs::remove_dir_all(&hub);
    }

    #[test]
    fn honours_oxide_home() {
        let dir = std::env::temp_dir().join(format!("oxide-home-{}", std::process::id()));
        // SAFETY: single-threaded test process for this variable.
        unsafe { std::env::set_var("OXIDE_HOME", &dir) };
        let paths = OxidePaths::discover().unwrap();
        assert_eq!(paths.home, dir);
        assert_eq!(paths.models, dir.join("models"));
        assert_eq!(paths.chats, dir.join("chats"));
        assert_eq!(paths.run, dir.join("run"));
        assert_eq!(paths.settings, dir.join("settings.json"));
        paths.ensure().unwrap();
        assert!(paths.chats.is_dir());
        assert!(paths.run.is_dir());
        unsafe { std::env::remove_var("OXIDE_HOME") };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn newest_hf_snapshot_wins_and_repo_dedupes() {
        let root = std::env::temp_dir().join(format!("oxide-hf-{}", std::process::id()));
        let repo = root.join("models--org--demo");
        let old = repo.join("snapshots/aaaaaaaa1111");
        let new = repo.join("snapshots/bbbbbbbb2222");
        std::fs::create_dir_all(&old).unwrap();
        std::fs::create_dir_all(&new).unwrap();
        std::fs::write(old.join("config.json"), "{}").unwrap();
        std::fs::write(new.join("config.json"), "{}").unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), "bbbbbbbb2222").unwrap();
        let mut found = Vec::new();
        collect_hf_snapshots(&root, &mut found);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "org/demo@bbbbbbbb");
        assert_eq!(found[0].repo_id.as_deref(), Some("org/demo"));
        assert_eq!(found[0].revision.as_deref(), Some("bbbbbbbb2222"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolution_handles_paths_names_case_and_ambiguity() {
        let root = std::env::temp_dir().join(format!("oxide-resolve-{}", std::process::id()));
        let a = root.join("models/Org/Alpha");
        let b = root.join("models/Other/Beta");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        std::fs::write(a.join("config.json"), "{}").unwrap();
        std::fs::write(b.join("config.json"), "{}").unwrap();
        let paths = OxidePaths {
            home: root.clone(),
            models: root.join("models"),
            cache: root.join("cache"),
            logs: root.join("logs"),
            chats: root.join("chats"),
            run: root.join("run"),
            settings: root.join("settings.json"),
            hf_cache: root.join("hf"),
        };
        assert_eq!(paths.resolve_model("alpha").unwrap().path, a);
        assert_eq!(paths.resolve_model("Org/Alpha").unwrap().path, a);
        let explicit = root.join("elsewhere");
        std::fs::create_dir_all(&explicit).unwrap();
        assert_eq!(
            paths
                .resolve_model(explicit.to_str().unwrap())
                .unwrap()
                .path,
            explicit
        );
        assert!(matches!(
            paths.resolve_model("missing"),
            Err(ModelLookupError::NotFound { .. })
        ));
        let dup1 = root.join("models/x/Dup");
        let dup2 = root.join("models/y/dup");
        std::fs::create_dir_all(&dup1).unwrap();
        std::fs::create_dir_all(&dup2).unwrap();
        std::fs::write(dup1.join("config.json"), "{}").unwrap();
        std::fs::write(dup2.join("config.json"), "{}").unwrap();
        assert!(matches!(
            paths.resolve_model("dup"),
            Err(ModelLookupError::Ambiguous { .. })
        ));
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn resolves_cached_adapter_repo_without_model_config() {
        let root = std::env::temp_dir().join(format!("oxide-adapter-{}", std::process::id()));
        let repo = root.join("hf/models--harness-hub--Qwen4-adapter");
        let old = repo.join("snapshots/aaaa1111");
        let new = repo.join("snapshots/bbbb2222");
        std::fs::create_dir_all(&old).unwrap();
        std::fs::create_dir_all(&new).unwrap();
        std::fs::write(old.join("adapter_config.json"), "{}").unwrap();
        std::fs::write(new.join("adapter_config.json"), "{}").unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), "bbbb2222").unwrap();
        let paths = OxidePaths {
            home: root.clone(),
            models: root.join("models"),
            cache: root.join("cache"),
            logs: root.join("logs"),
            chats: root.join("chats"),
            run: root.join("run"),
            settings: root.join("settings.json"),
            hf_cache: root.join("hf"),
        };
        let resolved = paths.resolve_artifact("harness-hub/Qwen4-adapter").unwrap();
        assert_eq!(resolved.path, new);
        assert!(paths.resolve_model("harness-hub/Qwen4-adapter").is_err());
        let _ = std::fs::remove_dir_all(&root);
    }
}
