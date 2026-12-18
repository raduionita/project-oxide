mod common;

use std::fs;

use common::{TempDir, names};
use oxide_chats::{SETTINGS_VERSION, Settings};

#[test]
fn settings_roundtrip_and_atomic_save() {
    let tmp = TempDir::new("oxide-settings");
    let path = tmp.path().join("nested").join("settings.json");
    let settings = Settings {
        last_model: Some("qvonyx/Qwen4".to_string()),
        reasoning: "low".to_string(),
        last_server_url: Some("http://127.0.0.1:1234".to_string()),
        window_width: Some(1280),
        window_height: Some(800),
        window_maximized: Some(true),
        ..Settings::default()
    };
    settings.save(&path).unwrap();
    let loaded = Settings::load(&path);
    assert_eq!(loaded, settings);
    assert_eq!(loaded.version, SETTINGS_VERSION);

    let parent = path.parent().unwrap();
    assert!(!names(parent).iter().any(|name| name.starts_with(".tmp-")));
    let raw = fs::read_to_string(&path).unwrap();
    assert!(raw.ends_with('\n'));

    // Saving again replaces atomically without leftover temp files.
    let mut updated = loaded;
    updated.reasoning = "medium".to_string();
    updated.last_server_url = None;
    updated.save(&path).unwrap();
    assert_eq!(Settings::load(&path), updated);
    assert!(!names(parent).iter().any(|name| name.starts_with(".tmp-")));
}

#[test]
fn settings_load_defaults_on_missing_corrupt_or_future() {
    let tmp = TempDir::new("oxide-settings-defaults");
    let missing = tmp.path().join("missing.json");
    let loaded = Settings::load(&missing);
    assert_eq!(loaded, Settings::default());
    assert_eq!(loaded.version, 1);
    assert_eq!(loaded.reasoning, "high");

    let corrupt = tmp.path().join("corrupt.json");
    fs::write(&corrupt, "{not json").unwrap();
    assert_eq!(Settings::load(&corrupt), Settings::default());

    let future = tmp.path().join("future.json");
    fs::write(
        &future,
        r#"{"version":2,"last_model":"future","reasoning":"max"}"#,
    )
    .unwrap();
    assert_eq!(Settings::load(&future), Settings::default());

    let sparse = tmp.path().join("sparse.json");
    fs::write(&sparse, r#"{"version":1,"last_model":"m"}"#).unwrap();
    let loaded = Settings::load(&sparse);
    assert_eq!(loaded.last_model.as_deref(), Some("m"));
    assert_eq!(loaded.reasoning, "high");
    assert_eq!(loaded.last_server_url, None);
    assert_eq!(loaded.window_width, None);

    let empty_reasoning = tmp.path().join("empty.json");
    fs::write(
        &empty_reasoning,
        r#"{"version":1,"last_model":null,"reasoning":"  "}"#,
    )
    .unwrap();
    assert_eq!(Settings::load(&empty_reasoning).reasoning, "high");

    // Empty reasoning is normalized before writing.
    let path = tmp.path().join("normalized.json");
    let settings = Settings {
        reasoning: " ".to_string(),
        ..Settings::default()
    };
    settings.save(&path).unwrap();
    assert_eq!(Settings::load(&path).reasoning, "high");
}
