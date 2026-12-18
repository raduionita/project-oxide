mod common;

use std::fs;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, SystemTime};

use common::{TempDir, names};
use oxide_chats::{
    AssistantDelta, CHAT_VERSION, Chat, ChatError, ChatStore, Message, MessageState, Role, Usage,
    derive_title,
};

fn no_temp_files(dir: &std::path::Path) -> bool {
    !names(dir).iter().any(|name| name.starts_with(".tmp-"))
}

#[test]
fn title_generation_collapses_and_caps() {
    assert_eq!(derive_title("  hello \n\t world  "), "hello world");
    assert_eq!(derive_title("   \n\t "), "New chat");
    assert_eq!(derive_title(""), "New chat");
    let long = "abcdefghij".repeat(10);
    let title = derive_title(&long);
    assert_eq!(title.chars().count(), 60);
    assert_eq!(title, long[..60]);
    let unicode = "é".repeat(80);
    let title = derive_title(&unicode);
    assert_eq!(title.chars().count(), 60);
    assert_eq!(title, "é".repeat(60));
}

#[test]
fn create_append_and_delete_roundtrip() {
    let tmp = TempDir::new("oxide-chats-basic");
    let store = ChatStore::new(tmp.path()).unwrap();
    let chat = store.create_chat(Some("model-a")).unwrap();
    assert_eq!(chat.version, CHAT_VERSION);
    assert_eq!(chat.revision, 1);
    assert_eq!(chat.title, "New chat");
    assert_eq!(chat.model.as_deref(), Some("model-a"));
    assert_eq!(chat.reasoning, "high");

    let user = store
        .append_user_message(&chat.id, "  first   prompt ")
        .unwrap();
    assert_eq!(user.role, Role::User);
    assert_eq!(user.content, "  first   prompt ");
    assert_eq!(user.state, MessageState::Complete);
    let loaded = store.load(&chat.id).unwrap();
    assert_eq!(loaded.revision, 2);
    assert_eq!(loaded.title, "first prompt");
    assert_eq!(loaded.messages.len(), 1);

    let second = store.append_user_message(&chat.id, "second").unwrap();
    assert_eq!(second.role, Role::User);
    assert_eq!(store.load(&chat.id).unwrap().title, "first prompt");

    let created = store.create_with_user(None, "  named   chat ").unwrap();
    assert_eq!(created.title, "named chat");
    assert_eq!(created.messages.len(), 1);
    assert_eq!(store.load(&created.id).unwrap().title, "named chat");

    store.delete(&chat.id).unwrap();
    assert!(matches!(store.load(&chat.id), Err(ChatError::NotFound(_))));
    assert!(matches!(
        store.delete(&chat.id),
        Err(ChatError::NotFound(_))
    ));
    assert!(no_temp_files(tmp.path()));
}

#[test]
fn invalid_ids_are_rejected() {
    let tmp = TempDir::new("oxide-chats-ids");
    let store = ChatStore::new(tmp.path()).unwrap();
    assert!(matches!(
        store.load("../escape"),
        Err(ChatError::InvalidId(_))
    ));
    assert!(matches!(store.load(""), Err(ChatError::InvalidId(_))));
    assert!(matches!(store.delete("a/b"), Err(ChatError::InvalidId(_))));
    let mut chat = Chat::new(None);
    chat.id = "bad id".to_string();
    assert!(matches!(
        store.save(&mut chat),
        Err(ChatError::InvalidId(_))
    ));
}

#[test]
fn conflict_never_overwrites_newer_chat() {
    let tmp = TempDir::new("oxide-chats-conflict");
    let store = ChatStore::new(tmp.path()).unwrap();
    let fresh = store.create_with_user(Some("m"), "hello").unwrap();
    let stale = fresh.clone();

    let mut current = fresh;
    current.title = "newer".to_string();
    store.save(&mut current).unwrap();
    assert_eq!(current.revision, 2);

    let mut stale_write = stale.clone();
    stale_write.title = "older".to_string();
    let err = store.save(&mut stale_write).unwrap_err();
    match err {
        ChatError::Conflict {
            expected,
            current_revision,
            current,
        } => {
            assert_eq!(expected, 1);
            assert_eq!(current_revision, 2);
            assert_eq!(current.title, "newer");
            assert_eq!(current.revision, 2);
        }
        other => panic!("unexpected error: {other}"),
    }
    assert_eq!(stale_write.revision, 1);
    assert_eq!(store.load(&current.id).unwrap().title, "newer");
    assert!(no_temp_files(tmp.path()));
}

#[test]
fn concurrent_save_has_exactly_one_winner() {
    let tmp = TempDir::new("oxide-chats-race-save");
    let store = ChatStore::new(tmp.path()).unwrap();
    let base = store.create_with_user(None, "base").unwrap();
    let barrier = Arc::new(Barrier::new(6));
    let mut handles = Vec::new();
    for worker in 0..6 {
        let mut chat = base.clone();
        let store = store.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            chat.title = format!("worker-{worker}");
            barrier.wait();
            store.save(&mut chat).map(|()| chat.revision)
        }));
    }
    let results = handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
    assert_eq!(
        results
            .iter()
            .filter(|r| matches!(r, Err(ChatError::Conflict { .. })))
            .count(),
        5
    );
    let loaded = store.load(&base.id).unwrap();
    assert_eq!(loaded.revision, 2);
    assert!(loaded.title.starts_with("worker-"));
    assert!(no_temp_files(tmp.path()));
}

#[test]
fn concurrent_updates_serialize_revisions() {
    let tmp = TempDir::new("oxide-chats-race-update");
    let store = ChatStore::new(tmp.path()).unwrap();
    let chat = store.create_chat(None).unwrap();
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for worker in 0..8 {
        let store = store.clone();
        let barrier = Arc::clone(&barrier);
        let id = chat.id.clone();
        handles.push(thread::spawn(move || {
            barrier.wait();
            store.update(&id, |chat| {
                chat.messages.push(Message::user(format!("msg-{worker}")));
                Ok(())
            })
        }));
    }
    let mut revisions = Vec::new();
    for handle in handles {
        let updated = handle.join().unwrap().unwrap();
        revisions.push(updated.revision);
    }
    revisions.sort_unstable();
    assert_eq!(revisions, (2..=9).collect::<Vec<_>>());
    let loaded = store.load(&chat.id).unwrap();
    assert_eq!(loaded.revision, 9);
    assert_eq!(loaded.messages.len(), 8);
    assert!(no_temp_files(tmp.path()));
}

#[test]
fn stale_lock_is_reclaimed() {
    let tmp = TempDir::new("oxide-chats-stale-lock");
    let store = ChatStore::new(tmp.path()).unwrap();
    let chat = store.create_with_user(None, "locked").unwrap();
    let lock = tmp.path().join(format!("{}.lock", chat.id));
    fs::write(&lock, "999999\n").unwrap();
    let file = fs::OpenOptions::new().write(true).open(&lock).unwrap();
    file.set_modified(SystemTime::now() - Duration::from_secs(120))
        .unwrap();
    drop(file);

    let updated = store
        .update(&chat.id, |chat| {
            chat.title = "reclaimed".to_string();
            Ok(())
        })
        .unwrap();
    assert_eq!(updated.title, "reclaimed");
    assert_eq!(updated.revision, 2);
    assert!(!lock.exists());
    assert!(no_temp_files(tmp.path()));
}

#[test]
fn corrupt_and_future_files_are_skipped_with_warnings() {
    let tmp = TempDir::new("oxide-chats-corrupt");
    let store = ChatStore::new(tmp.path()).unwrap();
    let valid = store.create_with_user(None, "valid").unwrap();
    fs::write(tmp.path().join("bad.json"), "{not valid json").unwrap();

    let mut future = Chat::new(None);
    future.id = "future".to_string();
    future.version = CHAT_VERSION + 1;
    future.title = "from the future".to_string();
    fs::write(
        tmp.path().join("future.json"),
        serde_json::to_vec_pretty(&future).unwrap(),
    )
    .unwrap();
    fs::write(tmp.path().join("orphan.lock"), "1\n").unwrap();
    fs::write(tmp.path().join(".tmp-1-2"), "{}").unwrap();

    let recent = store.recent().unwrap();
    assert_eq!(recent.chats.len(), 1);
    assert_eq!(recent.chats[0].id, valid.id);
    assert_eq!(recent.chats[0].title, "valid");
    assert_eq!(recent.chats[0].message_count, 1);
    assert_eq!(recent.warnings.len(), 2);
    assert!(recent.warnings.iter().any(|w| w.file == "bad.json"));
    assert!(recent.warnings.iter().any(|w| w.file == "future.json"));
    assert_eq!(store.list_recent().unwrap(), recent.chats);

    assert!(matches!(store.load("bad"), Err(ChatError::Corrupt { .. })));
    assert!(matches!(
        store.load("future"),
        Err(ChatError::UnsupportedVersion {
            found: 2,
            supported: 1
        })
    ));

    let index = fs::read_to_string(tmp.path().join("index.json")).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&index).unwrap();
    assert_eq!(parsed["version"], 1);
    assert_eq!(parsed["chats"].as_array().unwrap().len(), 1);
    assert_eq!(parsed["chats"][0]["id"], valid.id);
}

#[test]
fn recent_orders_by_updated_desc_then_id_desc_and_rebuilds_index() {
    let tmp = TempDir::new("oxide-chats-recent");
    let store = ChatStore::new(tmp.path()).unwrap();
    let first = store.create_with_user(None, "first").unwrap();
    thread::sleep(Duration::from_millis(4));
    let second = store.create_with_user(None, "second").unwrap();
    thread::sleep(Duration::from_millis(4));
    assert_eq!(
        store
            .list_recent()
            .unwrap()
            .iter()
            .map(|summary| summary.id.clone())
            .collect::<Vec<_>>(),
        vec![second.id.clone(), first.id.clone()]
    );

    // Touching the older chat moves it to the front.
    thread::sleep(Duration::from_millis(4));
    store
        .update(&first.id, |chat| {
            chat.title = "first again".to_string();
            Ok(())
        })
        .unwrap();
    let recent = store.recent().unwrap();
    assert_eq!(recent.chats[0].id, first.id);
    assert_eq!(recent.chats[0].title, "first again");
    assert_eq!(recent.chats[1].id, second.id);

    // A stale index is rebuilt from the chat files.
    let index_path = tmp.path().join("index.json");
    assert!(index_path.exists());
    fs::write(
        &index_path,
        serde_json::to_vec(&serde_json::json!({
            "version": 1,
            "chats": [{
                "id": "ghost",
                "title": "stale",
                "updated_at": 1,
                "model": null,
                "message_count": 0
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    let rebuilt = store.recent().unwrap();
    assert_eq!(rebuilt.chats.len(), 2);
    let parsed: serde_json::Value =
        serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
    assert_eq!(parsed["chats"].as_array().unwrap().len(), 2);
    assert_eq!(parsed["chats"][0]["id"], first.id);

    // Corrupt index and delete-triggered index invalidation both recover.
    fs::write(&index_path, "junk").unwrap();
    assert_eq!(store.recent().unwrap().chats.len(), 2);
    store.delete(&second.id).unwrap();
    let after_delete = store.recent().unwrap();
    assert_eq!(after_delete.chats.len(), 1);
    let parsed: serde_json::Value =
        serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
    assert_eq!(parsed["chats"].as_array().unwrap().len(), 1);
}

#[test]
fn recent_ties_break_by_id_desc() {
    let tmp = TempDir::new("oxide-chats-ties");
    let store = ChatStore::new(tmp.path()).unwrap();
    for id in ["tie-a", "tie-b", "tie-c"] {
        let mut chat = Chat::new(None);
        chat.id = id.to_string();
        chat.title = id.to_string();
        chat.created_at = 1000;
        chat.updated_at = 1000;
        chat.revision = 1;
        fs::write(
            tmp.path().join(format!("{id}.json")),
            serde_json::to_vec_pretty(&chat).unwrap(),
        )
        .unwrap();
    }
    let ids = store
        .list_recent()
        .unwrap()
        .into_iter()
        .map(|summary| summary.id)
        .collect::<Vec<_>>();
    assert_eq!(ids, vec!["tie-c", "tie-b", "tie-a"]);
}

#[test]
fn streaming_checkpoint_finish_and_recovery() {
    let tmp = TempDir::new("oxide-chats-stream");
    let store = ChatStore::new(tmp.path()).unwrap();
    let chat = store.create_with_user(Some("qwen"), "hello").unwrap();
    let user_id = chat.messages[0].id.clone();

    let streaming = store
        .begin_assistant(&chat.id, Some("qwen"), Some("high"))
        .unwrap();
    assert_eq!(streaming.role, Role::Assistant);
    assert_eq!(streaming.state, MessageState::Streaming);
    assert_eq!(store.load(&chat.id).unwrap().revision, 2);

    let checkpoint = store
        .set_assistant_checkpoint(&chat.id, &streaming.id, "partial", "thinking")
        .unwrap();
    assert_eq!(checkpoint.content, "partial");
    assert_eq!(checkpoint.reasoning, "thinking");
    assert_eq!(checkpoint.state, MessageState::Streaming);

    let delta = store
        .append_assistant_delta(
            &chat.id,
            &streaming.id,
            AssistantDelta::new(" more", " answer"),
        )
        .unwrap();
    assert_eq!(delta.content, "partial answer");
    assert_eq!(delta.reasoning, "thinking more");
    let delta = store
        .append_assistant_delta(&chat.id, &streaming.id, AssistantDelta::content("!"))
        .unwrap();
    assert_eq!(delta.content, "partial answer!");

    assert!(matches!(
        store.append_assistant_delta(&chat.id, &user_id, AssistantDelta::content("x")),
        Err(ChatError::NotAssistant { .. })
    ));
    assert!(matches!(
        store.finish_assistant(&chat.id, "missing", None, MessageState::Complete, None),
        Err(ChatError::MessageNotFound { .. })
    ));

    let usage = Usage {
        pp_tps: Some(120.5),
        ttft_ms: Some(42.0),
        tg_tps: Some(31.25),
        prompt_tokens: 12,
        completion_tokens: 7,
        ram_bytes: Some(1024),
    };
    let finished = store
        .finish_assistant(
            &chat.id,
            &streaming.id,
            Some(usage.clone()),
            MessageState::Complete,
            None,
        )
        .unwrap();
    assert_eq!(finished.state, MessageState::Complete);
    assert_eq!(finished.usage, Some(usage));
    let loaded = store.load(&chat.id).unwrap();
    assert_eq!(
        loaded
            .messages
            .iter()
            .find(|message| message.id == streaming.id)
            .unwrap()
            .content,
        "partial answer!"
    );

    // Cancelling one streaming message flips only that message.
    let cancelled = store.begin_assistant(&chat.id, None, None).unwrap();
    store
        .append_assistant_delta(&chat.id, &cancelled.id, AssistantDelta::content("cut"))
        .unwrap();
    store.mark_interrupted(&chat.id, &cancelled.id).unwrap();
    let loaded = store.load(&chat.id).unwrap();
    assert_eq!(
        loaded
            .messages
            .iter()
            .find(|message| message.id == cancelled.id)
            .unwrap()
            .state,
        MessageState::Interrupted
    );

    // Complete messages stay untouched by mark_interrupted.
    let before = store.load(&chat.id).unwrap().revision;
    store.mark_interrupted(&chat.id, &streaming.id).unwrap();
    assert_eq!(store.load(&chat.id).unwrap().revision, before);

    // Startup recovery converts stale streaming checkpoints across chats.
    let stale = store.begin_assistant(&chat.id, None, None).unwrap();
    assert_eq!(
        store
            .load(&chat.id)
            .unwrap()
            .messages
            .iter()
            .find(|m| m.id == stale.id)
            .unwrap()
            .state,
        MessageState::Streaming
    );
    let other = store.create_with_user(None, "other").unwrap();
    let other_stream = store.begin_assistant(&other.id, None, None).unwrap();
    let report = store.recover_all().unwrap();
    assert_eq!(report.messages_interrupted, 2);
    assert!(report.chats.contains(&chat.id));
    assert!(report.chats.contains(&other.id));
    assert_eq!(report.warnings.len(), 0);
    let loaded = store.load(&chat.id).unwrap();
    assert_eq!(
        loaded
            .messages
            .iter()
            .find(|m| m.id == stale.id)
            .unwrap()
            .state,
        MessageState::Interrupted
    );
    let other_loaded = store.load(&other.id).unwrap();
    assert_eq!(
        other_loaded
            .messages
            .iter()
            .find(|m| m.id == other_stream.id)
            .unwrap()
            .state,
        MessageState::Interrupted
    );
    assert_eq!(store.recover_all().unwrap().chats.len(), 0);

    // Single chat recovery is idempotent once clean.
    let once = store.recover_interrupted(&chat.id).unwrap();
    let twice = store.recover_interrupted(&chat.id).unwrap();
    assert_eq!(once.revision, twice.revision);
}

#[test]
fn complete_message_helper_sets_usage() {
    let tmp = TempDir::new("oxide-chats-complete");
    let store = ChatStore::new(tmp.path()).unwrap();
    let chat = store.create_with_user(None, "hi").unwrap();
    let assistant = store.begin_assistant(&chat.id, None, None).unwrap();
    let usage = Usage {
        prompt_tokens: 3,
        completion_tokens: 5,
        ..Usage::default()
    };
    let done = store
        .complete_message(&chat.id, &assistant.id, Some(usage.clone()))
        .unwrap();
    assert_eq!(done.state, MessageState::Complete);
    assert_eq!(done.usage, Some(usage));
    assert_eq!(done.error, None);
}

#[test]
fn separate_tui_and_gui_stores_share_a_chat_without_overwriting() {
    let tmp = TempDir::new("oxide-chats-tui-gui");
    let tui = ChatStore::new(tmp.path()).unwrap();
    let gui = ChatStore::new(tmp.path()).unwrap();
    let chat = tui.create_with_user(Some("m"), "hello").unwrap();

    // TUI and GUI open the same revision, then one writes first.
    let mut from_tui = chat.clone();
    let mut second_store = chat.clone();
    from_tui.title = "tui title".into();
    tui.save(&mut from_tui).unwrap();
    second_store.messages.push(Message::user("from gui"));
    second_store.title = "gui title".into();
    match gui.save(&mut second_store) {
        Err(ChatError::Conflict {
            expected,
            current_revision,
            current,
        }) => {
            assert_eq!(expected, 1);
            assert_eq!(current_revision, 2);
            assert_eq!(current.title, "tui title");
        }
        other => panic!("expected a revision conflict, got {other:?}"),
    }
    assert_eq!(tui.load(&chat.id).unwrap().title, "tui title");

    // Retrying against the current revision keeps both edits.
    let mut merged = gui.load(&chat.id).unwrap();
    merged.messages.push(Message::user("from gui"));
    merged.title = "merged".into();
    gui.save(&mut merged).unwrap();
    let loaded = tui.load(&chat.id).unwrap();
    assert_eq!(loaded.title, "merged");
    assert_eq!(loaded.messages.len(), 2);
    assert!(no_temp_files(tmp.path()));
}
