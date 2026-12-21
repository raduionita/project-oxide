//! Temporary: times prefill kernel families with allowlist filters.
use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let prompt = std::env::args().nth(2).ok_or("prompt")?;
    let text = std::fs::read_to_string(&prompt)?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&text)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(4096).collect();
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    if let Some(error) = model.gpu_error() {
        return Err(format!("plan: {error}").into());
    }
    let _ = model.prefill(&tokens)?;
    let groups: Vec<(&str, &str)> = vec![
        ("full", ""),
        ("dense", "gemm_q4_half_direct32_h,gemm_q4_reduce_rows"),
        ("direct", "gemm_q4_half_direct32_h"),
        ("reduce_rows", "gemm_q4_reduce_rows"),
        ("gdn_scan", "q4_gdn_scan_chunk"),
        ("qsa_attn", "qsa_attn_sparse_rows"),
        ("hyper_only", "gemm_half_hyper_up_mix2"),
        ("hyper_up", "gemm_half_hyper_up_mix2"),
        ("rmsnorm", "rmsnorm_rows"),
        ("moe_reduce", "moe_reduce_half"),
        (
            "qsa",
            "qsa_prepare_queries,qsa_pool_keys,qsa_score_rows,qsa_select_rows,qsa_group_masks,qsa_attn_sparse_rows,q4_attn_qkv_rows",
        ),
        (
            "gdn",
            "q4_gdn_conv_scan,q4_gdn_conv_advance,gdn_prep_rows,q4_gdn_scan_chunk,gated_norm_rows",
        ),
        (
            "moe_all",
            "router_mpp_rows,router_topk,shared_logit_rows,moe_count,moe_prefix,moe_scatter,moe_gather_half,moe_gather_q4_mpp32,swiglu_rows,f32_to_half_rows",
        ),
        ("moe_mpp", "moe_gather_q4_mpp32"),
        (
            "prep",
            "rmsnorm_rows,rmsnorm_rows_prepare_dual,hyper_post,gemm_half_hyper_up_mix2,hyper_mix,hyper_mix_prepare",
        ),
    ];
    for (label, list) in groups {
        model.set_filter(if list.is_empty() {
            None
        } else {
            Some(Box::leak(list.to_string().into_boxed_str()))
        });
        model.reset();
        let t = Instant::now();
        let result = model.prefill(&tokens);
        let wall = t.elapsed().as_secs_f64() * 1e3;
        let gpu = model.last_timing().map_or(0.0, |t| t.device_s * 1e3);
        match result {
            Ok(logits) => println!(
                "{label:12} wall={wall:8.2}ms gpu={gpu:8.2}ms finite={}",
                logits.iter().all(|v| v.is_finite())
            ),
            Err(error) => println!("{label:12} error={error}"),
        }
    }
    Ok(())
}
