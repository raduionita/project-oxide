//! Temporary: times the tree verify plan with selected kernel groups removed.
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let draft_dir = std::env::args().nth(2).ok_or("draft")?;
    let prompt: usize = std::env::args()
        .nth(3)
        .map_or(Ok(2100), |v: String| v.parse())?;
    let depth: usize = std::env::args()
        .nth(4)
        .map_or(Ok(7), |v: String| v.parse())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(prompt).collect();
    let taps = oxide_engine::dflash2::Dflash2Config::from_dir(Path::new(&draft_dir))?.taps;
    let weights = Arc::new(match std::env::var_os("OXIDE_LORA_DIR") {
        Some(lora) => Qwen4Weights::load_with_lora(Path::new(&dir), Path::new(&lora))?,
        None => Qwen4Weights::load(Path::new(&dir))?,
    });
    let mut model = Qwen4Model::from_weights_with_context_taps(weights.clone(), 16_384, &taps);
    let (logits, taps_vec) = oxide_engine::spec::LanguageModel::prefill_taps(&mut model, &tokens)?;
    let mut proposer =
        oxide_engine::dflash2::Dflash2Proposer::load(Path::new(&draft_dir), weights)?;
    oxide_engine::spec::Proposer::observe(&mut proposer, &tokens);
    oxide_engine::spec::Proposer::observe_taps(&mut proposer, &taps_vec)?;
    let mut history = tokens.clone();
    history.push(oxide_engine::spec::argmax(&logits));
    let tree = oxide_engine::spec::TreeProposer::propose_tree(
        &mut proposer,
        &oxide_engine::spec::ProposalState {
            history: &history,
            hidden: None,
            depth,
        },
    )?;
    println!("rows={} depth={}", tree.tokens.len(), depth);
    if std::env::var_os("PRINT_TOKENS").is_some() {
        println!("tree_tokens={:?} depths={:?} ancestors={:?}", tree.tokens, tree.depths, tree.ancestors);
    }
    let check = model.forward_verify_tree_tokens_taps(&tree.tokens, &tree.ancestors, &tree.depths)?;
    if std::env::var_os("PRINT_TOKENS").is_some() {
        println!("row_tokens={:?}", check.0);
    }
    let all: Vec<&'static str> = model
        .verify_tree_names()
        .into_iter()
        .map(|(name, _)| name)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    let groups: Vec<Vec<&str>> = vec![
        vec!["moe_q4_gate_up_col_smem_tree4", "moe_q4_down_col4_smem_tree4"],
        vec!["moe_q4_gate_up_col_smem_tree4"],
        vec!["moe_q4_down_col4_smem_tree4"],
        vec!["dense_gemm_r8"],
        vec!["dense_gemm_r8_fused"],
        vec!["dense_gemm_r8_x2"],
        vec!["lora_down", "lora_up_qkv_add", "lora_up_o_add"],
        vec!["rmsnorm_rows_prepare_dual", "hyper_post_prepare", "hyper_mix_prepare"],
        vec!["router_rows_grouped", "router_topk_tree", "moe_prefix_scatter", "moe_reduce", "moe_gather_half"],
        vec!["q4_gdn_conv_scan_tree", "q4_gdn_transform_tree", "q4_gdn_scan_tree", "gated_norm_rows"],
        vec!["q4_attn_qkv_tree_rows", "qsa_prepare_queries", "qsa_pool_tree", "qsa_score_tree_hist", "qsa_score_tree_own", "qsa_select_rows", "qsa_tree_remap_compact", "qsa_attn_gather_split_tree", "qsa_attn_merge_rows"],
        vec!["moe_q4_gate_up"],
        vec!["moe_q4_down"],
        vec!["swiglu_prepare"],
        vec!["moe_q4_gate_up_mp_tiled_tree"],
        vec!["moe_q4_down_mp_tiled_tree"],
        vec!["moe_q4_gate_up_mp_tiled_tree", "moe_q4_down_mp_tiled_tree"],
        vec!["dense_gemm_r8", "dense_gemm_r8_fused", "dense_gemm_r8_x2", "dense_prepare16", "rmsnorm_rows_prepare_dual", "hyper_post_prepare", "hyper_mix_prepare"],
    ];
    let old_groups: Vec<Vec<&str>> = vec![
        vec!["dense_gemm_r16"],
        vec!["dense_gemm_r16_both"],
        vec!["moe_q4_gate_up_col_smem"],
        vec!["moe_q4_down_col4_smem"],
        vec!["qsa_attn_gather_split_tree"],
        vec!["gemm_half_hyper_up_mix2_f16"],
        vec!["dense_prepare16_dual"],
        vec!["rmsnorm_rows_prepare_dual"],
        vec!["hyper_post_prepare"],
        vec!["hyper_mix_prepare"],
        vec!["router_rows_grouped"],
        vec!["router_topk_tree"],
        vec!["moe_prefix"],
        vec![
            "dense_gemm_r8",
            "dense_gemm_r8_fused",
            "dense_gemm_r8_x2",
            "dense_prepare16",
        ],
        vec!["moe_q4_gate_up_col_smem", "moe_q4_down_col4_smem"],
        vec![
            "moe_gather_half",
            "router_rows_grouped",
            "router_topk_tree",
            "moe_prefix_scatter",
            "moe_reduce",
            "swiglu_prepare",
        ],
        vec![
            "q4_gdn_conv_scan_tree",
            "q4_gdn_transform_tree",
            "q4_gdn_scan_tree",
            "gated_norm_rows",
        ],
        vec![
            "q4_attn_qkv_tree_rows",
            "qsa_prepare_queries",
            "qsa_pool_tree",
            "qsa_score_tree_hist",
            "qsa_score_tree_own",
            "qsa_select_rows",
            "qsa_tree_remap_compact",
            "qsa_attn_gather_split_tree",
            "qsa_attn_merge_rows",
        ],
        vec![
            "rmsnorm_rows_prepare_dual",
            "hyper_post_prepare",
            "hyper_mix_prepare",
        ],
        vec!["moe_q4_gate_up_col_smem"],
        vec!["moe_q4_down_col4_smem"],
        vec!["dense_gemm_r8", "dense_gemm_r8_fused", "dense_gemm_r8_x2"],
    ];
    let _ = old_groups;
    let time = |model: &mut Qwen4Model,
                filter: Option<&'static str>|
     -> Result<(f64, f64), Box<dyn std::error::Error>> {
        model.set_filter(filter);
        for _ in 0..2 {
            let _ = model.forward_verify_tree_tokens_taps(
                &tree.tokens,
                &tree.ancestors,
                &tree.depths,
            )?;
        }
        let reps = 5;
        let started = Instant::now();
        let mut gpu = 0.0;
        for _ in 0..reps {
            let _ = model.forward_verify_tree_tokens_taps(
                &tree.tokens,
                &tree.ancestors,
                &tree.depths,
            )?;
            gpu += model.last_timing().map_or(0.0, |t| t.device_s);
        }
        model.set_filter(None);
        Ok((
            started.elapsed().as_secs_f64() * 1e3 / reps as f64,
            gpu * 1e3 / reps as f64,
        ))
    };
    let (full, full_gpu) = time(&mut model, None)?;
    println!("full {full:.2}ms gpu {full_gpu:.2}ms");
    if std::env::var_os("FULL_ONLY").is_some() {
        return Ok(());
    }
    for group in groups {
        let skip: HashSet<&str> = group.iter().copied().collect();
        let keep: Vec<&str> = all
            .iter()
            .copied()
            .filter(|name| !skip.contains(name))
            .collect();
        let filter: &'static str = Box::leak(keep.join(",").into_boxed_str());
        let (ms, gpu) = time(&mut model, Some(filter))?;
        println!(
            "without {:?}: {ms:.2}ms gpu {gpu:.2}ms delta {:.2}ms",
            group,
            full_gpu - gpu
        );
    }
    Ok(())
}
