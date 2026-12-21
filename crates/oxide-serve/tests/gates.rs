//! The four 0.4.0 exit gates, measured at the serving layer.
//!
//! Each test drives the real engine actor, not a mock: the point is that the
//! mechanisms the server uses are the mechanisms under test.

use std::sync::Arc;

use oxide_engine::pipeline::{LoopExecutor, LoopSpec, Mixer};
use oxide_engine::reasoning::{PostThinking, ReasoningConfig, Section};
use oxide_engine::sampler::SamplerConfig;
use oxide_models::ReferenceConfig;
use oxide_serve::engine::{Engine, EngineConfig, Event, Generate};
use oxide_serve::{AppState, ServeConfig, router};

/// Markers written with escapes: a literal angle-bracket pair must survive
/// every tool that touches this file.
const OPEN: &str = "\u{3c}think\u{3e}";
const CLOSE: &str = "\u{3c}/think\u{3e}";

/// Greedy sampling, so the same prompt always produces the same tokens.
fn greedy() -> SamplerConfig {
    SamplerConfig {
        temperature: 0.0,
        seed: 7,
        ..SamplerConfig::default()
    }
}

/// A geometry that is structurally identical to `tiny()` but narrow enough that
/// a 4K prefill costs milliseconds in a debug build. Isolation is a property of
/// the bookkeeping, not of the weight width.
fn narrow() -> ReferenceConfig {
    ReferenceConfig {
        hidden: 4,
        layers: 1,
        heads: 2,
        kv_heads: 1,
        head_dim: 2,
        ffn: 8,
        vocab: 128,
        rope_theta: 10_000.0,
        eps: 1e-6,
        qk_norm: false,
    }
}

struct Collected {
    reasoning: String,
    content: String,
    reasoning_tokens: usize,
    tokens: usize,
    done: bool,
}

fn collect(events: &flume::Receiver<Event>) -> Collected {
    let mut out = Collected {
        reasoning: String::new(),
        content: String::new(),
        reasoning_tokens: 0,
        tokens: 0,
        done: false,
    };
    while let Ok(event) = events.recv_timeout(std::time::Duration::from_secs(60)) {
        match event {
            Event::Chunk { section, text } => {
                if section == Section::Reasoning {
                    out.reasoning.push_str(&text);
                } else {
                    out.content.push_str(&text);
                }
            }
            Event::Done {
                tokens,
                reasoning_tokens,
                ..
            } => {
                out.done = true;
                out.tokens = tokens;
                out.reasoning_tokens = reasoning_tokens;
                break;
            }
        }
    }
    out
}

/// The token stream a prompt produces. Sampling reads logits, never decoded
/// text, so this sequence is the same whatever `decode` renders.
fn probe(prompt: &[u32], max_tokens: usize) -> Vec<u32> {
    let mut engine = Engine::start(EngineConfig::default()).expect("engine");
    let handle = engine.handle();
    let mut request = Generate::new(prompt.to_vec(), max_tokens);
    request.sampling = greedy();
    request.reasoning = false;
    let collected = collect(&handle.generate(request).expect("generate"));
    engine.shutdown();
    collected
        .content
        .split('\u{3c}')
        .filter_map(|piece| piece.trim_end_matches('\u{3e}').parse::<u32>().ok())
        .collect()
}

/// A prompt whose first generated token never comes back, so one token id can
/// stand for the opening marker without also standing for content.
fn marker_prompt() -> (Vec<u32>, u32) {
    let candidates = [
        vec![1u32, 1, 1, 1],
        vec![2, 3, 5, 7],
        vec![9, 4, 9, 4],
        vec![3, 1, 4, 1],
        vec![11, 6, 2, 8],
    ];
    for prompt in candidates {
        let sequence = probe(&prompt, 8);
        if sequence.len() == 8 && sequence.iter().filter(|&&id| id == sequence[0]).count() == 1 {
            return (prompt, sequence[0]);
        }
    }
    panic!("no prompt produced a distinct opening token");
}

fn reasoning_config(opener: u32, budget: usize, post: PostThinking) -> EngineConfig {
    EngineConfig {
        reasoning: ReasoningConfig {
            open: OPEN.to_string(),
            close: CLOSE.to_string(),
            budget,
            post_thinking: post,
        },
        decode: Arc::new(move |tokens| {
            tokens
                .iter()
                .map(|&token| {
                    if token == opener {
                        format!("{OPEN}scratch ")
                    } else {
                        format!("w{token} ")
                    }
                })
                .collect()
        }),
        ..EngineConfig::default()
    }
}

#[test]
fn eos_ends_the_turn_without_counting_as_output() {
    let prompt = vec![3, 1, 4, 1];
    let sequence = probe(&prompt, 8);
    let eos = sequence[0];
    let mut config = EngineConfig {
        stop_tokens: vec![eos],
        ..EngineConfig::default()
    };
    config.decode = Arc::new(|tokens| tokens.iter().map(u32::to_string).collect());
    let mut engine = Engine::start(config).expect("engine");
    let handle = engine.handle();
    let mut request = Generate::new(prompt, 8);
    request.sampling = greedy();
    request.reasoning = false;
    let collected = collect(&handle.generate(request).expect("generate"));
    assert!(collected.done);
    assert_eq!(collected.tokens, 0);
    assert_eq!(collected.content, "");
    engine.shutdown();
}

/// Gate 1: the budget is enforced and nothing from the reasoning span reaches
/// the content stream — not the markers, not the tokens.
#[test]
fn the_reasoning_budget_is_enforced_without_leaking_into_content() {
    let (prompt, opener) = marker_prompt();
    let mut engine =
        Engine::start(reasoning_config(opener, 3, PostThinking::Prune)).expect("engine");
    let handle = engine.handle();
    let mut request = Generate::new(prompt.clone(), 8);
    request.sampling = greedy();
    let collected = collect(&handle.generate(request).expect("generate"));

    assert!(collected.done, "the stream must terminate with Done");
    assert!(!collected.reasoning.is_empty(), "reasoning was expected");
    assert!(
        !collected.content.is_empty(),
        "content was expected after the forced close"
    );
    assert_eq!(
        collected.reasoning_tokens, 3,
        "the budget must stop reasoning at three tokens, got {}",
        collected.reasoning_tokens
    );
    assert!(
        !collected.content.contains("think"),
        "a marker leaked into content: {}",
        collected.content
    );
    assert!(
        !collected.reasoning.contains("think"),
        "the splitter must strip the markers themselves: {}",
        collected.reasoning
    );

    // The same request against a budget of one yields less reasoning and still
    // no leak, which proves the number above is the budget and not the model.
    engine.shutdown();
    let mut tighter =
        Engine::start(reasoning_config(opener, 1, PostThinking::Prune)).expect("engine");
    let mut request = Generate::new(prompt, 8);
    request.sampling = greedy();
    let collected = collect(&tighter.handle().generate(request).expect("generate"));
    assert_eq!(collected.reasoning_tokens, 1);
    assert!(!collected.content.contains("think"));
    tighter.shutdown();
}

/// Gate 2: four 4K requests run at once and each sees only its own state.
#[test]
fn four_concurrent_requests_stay_isolated() {
    let config = EngineConfig {
        model: narrow(),
        ..EngineConfig::default()
    };
    let mut engine = Engine::start(config).expect("engine");
    let handle = engine.handle();

    let prompts: Vec<Vec<u32>> = (0..4)
        .map(|index| {
            (0..4096)
                .map(|i| (i % 100) as u32 + 3 + index as u32)
                .collect()
        })
        .collect();

    let mut workers = Vec::new();
    for prompt in &prompts {
        let handle = handle.clone();
        let prompt = prompt.clone();
        workers.push(std::thread::spawn(move || {
            let mut request = Generate::new(prompt, 6);
            request.sampling = greedy();
            collect(&handle.generate(request).expect("generate"))
        }));
    }
    let together: Vec<Collected> = workers
        .into_iter()
        .map(|worker| worker.join().expect("worker"))
        .collect();

    // Each request must produce the same text alone as it did alongside three
    // others; any shared KV, sampler state or prefix would change the answer.
    for (index, prompt) in prompts.iter().enumerate() {
        let mut request = Generate::new(prompt.clone(), 6);
        request.sampling = greedy();
        let alone = collect(&handle.generate(request).expect("generate"));
        assert_eq!(alone.tokens, 6, "request {index} did not finish");
        assert_ne!(alone.content, "");
        assert_eq!(
            together[index].content, alone.content,
            "request {index} changed when other requests were in flight"
        );
    }
    // Distinct prompts must not collapse to the same answer.
    for a in 0..4 {
        for b in (a + 1)..4 {
            assert_ne!(
                together[a].content, together[b].content,
                "requests {a} and {b} shared a token stream"
            );
        }
    }
    engine.shutdown();
}

/// Gate 3: a draft checkpoint, when restored, continues identically.
#[test]
fn a_draft_checkpoint_restores_an_identical_continuation() {
    let mut engine = Engine::start(EngineConfig::default()).expect("engine");
    let handle = engine.handle();

    let prompt = vec![5u32, 6, 7, 8];
    let draft = handle.draft(prompt.clone()).expect("draft");
    assert_eq!(draft.position, prompt.len() + 1);
    assert!(draft.checkpoint.bytes() > 0);

    let extended: Vec<u32> = prompt
        .iter()
        .copied()
        .chain(std::iter::once(draft.token))
        .collect();

    let mut full = Generate::new(extended.clone(), 5);
    full.sampling = greedy();
    let without = collect(&handle.generate(full).expect("generate"));

    let mut resumed_request = Generate::new(extended, 5);
    resumed_request.sampling = greedy();
    resumed_request.resume = Some(draft.checkpoint.clone());
    let resumed = collect(&handle.generate(resumed_request).expect("generate"));

    assert_ne!(without.content, "");
    assert_ne!(resumed.content, "", "the restored run produced nothing");
    assert_eq!(
        without.content, resumed.content,
        "restoring the checkpoint must not change the continuation"
    );
    assert_eq!(without.tokens, resumed.tokens);
    engine.shutdown();
}

/// Page checkpoints let a longer prompt restore a shared 32-token-aligned prefix.
#[test]
fn a_partial_prompt_restores_from_a_page_checkpoint() {
    let config = EngineConfig {
        prefix_checkpoint_min_tokens: 0,
        prefix_checkpoint_spacing: 32,
        ..EngineConfig::default()
    };
    let mut engine = Engine::start(config.clone()).expect("engine");
    let handle = engine.handle();
    let prompt: Vec<u32> = (0..80).map(|i| (i * 7 + 3) % 120).collect();
    let mut first = Generate::new(prompt.clone(), 4);
    first.sampling = greedy();
    first.reasoning = false;
    let first_out = collect(&handle.generate(first).expect("generate"));
    assert!(first_out.done);
    assert_eq!(handle.counters().cache_hits, 0);

    let mut extended = prompt[..64].to_vec();
    extended.extend([5u32, 9, 11, 13, 17, 19, 23, 29]);
    let mut hot = Generate::new(extended.clone(), 4);
    hot.sampling = greedy();
    hot.reasoning = false;
    let shared = collect(&handle.generate(hot).expect("generate"));
    assert_eq!(
        handle.counters().cache_hits,
        1,
        "the 64-token page checkpoint should be reused"
    );

    let mut fresh_engine = Engine::start(config).expect("engine");
    let mut fresh = Generate::new(extended, 4);
    fresh.sampling = greedy();
    fresh.reasoning = false;
    let cold = collect(&fresh_engine.handle().generate(fresh).expect("generate"));
    assert_eq!(shared.content, cold.content);
    assert_eq!(shared.tokens, cold.tokens);
    engine.shutdown();
    fresh_engine.shutdown();
}

/// Hot prompt reuse: a repeated short prompt restores from the prefix cache and
/// continues exactly like the cold run.
#[test]
fn a_repeated_short_prompt_restores_from_the_prefix_cache() {
    let mut engine = Engine::start(EngineConfig::default()).expect("engine");
    let handle = engine.handle();
    let prompt = vec![5u32, 6, 7, 8];

    let mut cold = Generate::new(prompt.clone(), 5);
    cold.sampling = greedy();
    cold.reasoning = false;
    let first = collect(&handle.generate(cold).expect("generate"));
    assert_ne!(first.content, "");
    assert_eq!(
        handle.counters().cache_hits,
        0,
        "the first prompt must prefill from scratch"
    );

    let mut hot = Generate::new(prompt, 5);
    hot.sampling = greedy();
    hot.reasoning = false;
    let second = collect(&handle.generate(hot).expect("generate"));
    assert_eq!(
        handle.counters().cache_hits,
        1,
        "the repeated prompt must hit the prefix cache"
    );
    assert_eq!(
        first.content, second.content,
        "a restored prompt must continue identically"
    );
    engine.shutdown();
}

/// Gate 4: a two-pass loop is bitwise-equal to the same work unrolled by hand.
#[test]
fn a_two_pass_loop_matches_manual_execution_bitwise() {
    let spec = LoopSpec::new(0, 3, 2)
        .expect("spec")
        .with_mixers(vec![Mixer::Convex { weight: 0.25 }]);
    let executor = LoopExecutor::new(spec, 3).expect("executor");
    let mut state = vec![0.1f32, 0.2, 0.3];

    let step = |state: &mut Vec<f32>, _pass: &oxide_engine::pipeline::PassSchedule| {
        for (index, value) in state.iter_mut().enumerate() {
            *value = (*value * 1.25 + index as f32).sin();
        }
        Ok(Some(vec![1.0f32, 0.0]))
    };
    let mix = |state: &mut Vec<f32>, before: &Vec<f32>, weight: f32| {
        for (value, previous) in state.iter_mut().zip(before) {
            *value = *value * (1.0 - weight) + previous * weight;
        }
        Ok(())
    };
    let outcome = executor.run(&mut state, step, mix).expect("run");
    assert_eq!(outcome.passes_run, 2);
    assert!(!outcome.halted);
    assert_eq!(outcome.logits, Some(vec![1.0, 0.0]));

    // The manual unroll: the mixer sees the state as it was *before* the pass,
    // so the snapshot has to be taken first. Pass 0, mix, pass 1.
    let mut manual = vec![0.1f32, 0.2, 0.3];
    let before = manual.clone();
    for (index, value) in manual.iter_mut().enumerate() {
        *value = (*value * 1.25 + index as f32).sin();
    }
    for (value, previous) in manual.iter_mut().zip(&before) {
        *value = *value * 0.75 + previous * 0.25;
    }
    for (index, value) in manual.iter_mut().enumerate() {
        *value = (*value * 1.25 + index as f32).sin();
    }
    assert_eq!(
        state, manual,
        "the loop and the unroll must agree bit for bit"
    );
}

/// The server surface: status, metrics, chat, draft, and the refusal policy.
#[tokio::test]
async fn http_routes_answer_and_report_the_reference_path() {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let mut engine = Engine::start(reasoning_config(1, 8, PostThinking::Prune)).expect("engine");
    let state = AppState::new(
        engine.handle(),
        Arc::new(|text: &str| text.bytes().map(u32::from).collect()),
        "reference-tiny",
        true,
        oxide_serve::ChatTemplate::Plain,
    );
    let app = router(state);

    let status = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(status.status(), StatusCode::OK);
    let body = status.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["path"], "reference");
    assert_eq!(json["reference"], true);
    assert_eq!(json["fallback_visible"], true);
    assert_eq!(json["capacity"], 4);

    let metrics = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = metrics.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert!(text.contains("oxide_requests_total"), "{text}");

    let draft = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/draft")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"prompt":"abc","tokens":[5,6,7]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(draft.status(), StatusCode::OK);
    let body = draft.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["position"], 4);
    assert!(json["checkpoint_id"].as_str().unwrap().starts_with("cp-"));

    let chat = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-oxide-session", "gate-chat")
                .body(Body::from(
                    r#"{"model":"reference-tiny","messages":[{"role":"user","content":"hi"}],"max_tokens":3}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(chat.status(), StatusCode::OK);
    let body = chat.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["object"], "chat.completion");
    assert_eq!(json["choices"][0]["message"]["role"], "assistant");
    assert_eq!(json["oxide"]["session_id"], "gate-chat");
    assert!(json["oxide"]["pp_tps"].is_number());
    assert!(json["oxide"]["tg_tps"].is_number());

    let metrics = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = metrics.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("oxide_prompt_tokens_total"));
    assert!(text.contains("oxide_completion_tokens_total"));
    assert!(text.contains("oxide_prefill_seconds_total"));
    assert!(text.contains("oxide_decode_seconds_total"));

    // The refusal policy: forcing a path is not available in serve mode.
    let refused = ServeConfig {
        engine: EngineConfig::default(),
        encode: Arc::new(|text: &str| text.bytes().map(u32::from).collect()),
        model_name: "reference-tiny".to_string(),
        chat_template: oxide_serve::ChatTemplate::Plain,
        bind: "127.0.0.1:0".parse().unwrap(),
        allow_reference_fallback: true,
        force_path: Some("reference".to_string()),
        reasoning_default: None,
        thinking: oxide_serve::ThinkingMode::Auto,
        api_key: None,
    };
    assert!(refused.validate().is_err());

    engine.shutdown();
}
