//! Graph builders for the generic paths.
//!
//! `dense_attention` describes a plain decoder layer stack — `RMSNorm`, `GQA`
//! attention with `RoPE`, `SwiGLU` feed-forward — one token per step. It is the
//! graph the Update 0.2.0 gate executes and compares against the CPU reference
//! transformer in `oxide-models`, and it is the template the Qwen paths extend.
//!
//! Buffer names double as checkpoint tensor names for persistent buffers, so
//! `oxide_models::ReferenceModel::weight_views` and this builder must agree.
//! That agreement is asserted by the integration test at the bottom of the file.

use oxide_models::ReferenceConfig;

use crate::graph::{BufferId, BufferRole, BufferSpec, Graph, Op};

/// Builds the dense-attention decode graph for `config`.
///
/// The graph expects one token per [`crate::executor::Executor::execute`] call
/// and reads weights by these names:
///
/// ```text
/// token_embedding, final_norm, lm_head,
/// layers.{i}.attn_norm, layers.{i}.wq, layers.{i}.wk, layers.{i}.wv,
/// layers.{i}.wo, layers.{i}.ffn_norm, layers.{i}.w_gate, layers.{i}.w_up,
/// layers.{i}.w_down
/// ```
#[must_use]
pub fn dense_attention(config: &ReferenceConfig) -> Graph {
    let hidden = config.hidden;
    let q_width = config.heads * config.head_dim;
    let kv_width = config.kv_heads * config.head_dim;
    let ffn = config.ffn;
    let mut graph = Graph::new();

    let weight = |graph: &mut Graph, name: String, len: usize| -> BufferId {
        graph.buffer(BufferSpec {
            name,
            role: BufferRole::Persistent,
            len,
        })
    };

    let token_embedding = weight(&mut graph, "token_embedding".into(), config.vocab * hidden);
    let final_norm = weight(&mut graph, "final_norm".into(), hidden);
    let lm_head = weight(&mut graph, "lm_head".into(), config.vocab * hidden);

    let x = graph.buffer(BufferSpec {
        name: "x".into(),
        role: BufferRole::Scratch,
        len: hidden,
    });
    let normed = graph.buffer(BufferSpec {
        name: "normed".into(),
        role: BufferRole::Scratch,
        len: hidden,
    });
    let q = graph.buffer(BufferSpec {
        name: "q".into(),
        role: BufferRole::Scratch,
        len: q_width,
    });
    let k = graph.buffer(BufferSpec {
        name: "k".into(),
        role: BufferRole::Scratch,
        len: kv_width,
    });
    let v = graph.buffer(BufferSpec {
        name: "v".into(),
        role: BufferRole::Scratch,
        len: kv_width,
    });
    let attn_out = graph.buffer(BufferSpec {
        name: "attn_out".into(),
        role: BufferRole::Scratch,
        len: q_width,
    });
    let proj = graph.buffer(BufferSpec {
        name: "proj".into(),
        role: BufferRole::Scratch,
        len: hidden,
    });
    let gate = graph.buffer(BufferSpec {
        name: "gate".into(),
        role: BufferRole::Scratch,
        len: ffn,
    });
    let up = graph.buffer(BufferSpec {
        name: "up".into(),
        role: BufferRole::Scratch,
        len: ffn,
    });
    let act = graph.buffer(BufferSpec {
        name: "act".into(),
        role: BufferRole::Scratch,
        len: ffn,
    });
    let ffn_out = graph.buffer(BufferSpec {
        name: "ffn_out".into(),
        role: BufferRole::Scratch,
        len: hidden,
    });
    let logits = graph.buffer(BufferSpec {
        name: "logits".into(),
        role: BufferRole::Output,
        len: config.vocab,
    });

    graph.push(
        "embed",
        Op::Embedding {
            table: token_embedding,
            out: x,
        },
    );

    for layer in 0..config.layers {
        let name = |suffix: &str| format!("layers.{layer}.{suffix}");
        let attn_norm = weight(&mut graph, name("attn_norm"), hidden);
        let wq = weight(&mut graph, name("wq"), q_width * hidden);
        let wk = weight(&mut graph, name("wk"), kv_width * hidden);
        let wv = weight(&mut graph, name("wv"), kv_width * hidden);
        let wo = weight(&mut graph, name("wo"), hidden * q_width);
        let ffn_norm = weight(&mut graph, name("ffn_norm"), hidden);
        let w_gate = weight(&mut graph, name("w_gate"), ffn * hidden);
        let w_up = weight(&mut graph, name("w_up"), ffn * hidden);
        let w_down = weight(&mut graph, name("w_down"), hidden * ffn);

        let at = |node: &str| format!("layers.{layer}.{node}");
        graph.push(
            at("attn_norm"),
            Op::RmsNorm {
                x,
                weight: attn_norm,
                eps: config.eps,
                out: normed,
            },
        );
        graph.push(
            at("attn.q"),
            Op::MatMul {
                weight: wq,
                x: normed,
                out: q,
            },
        );
        graph.push(
            at("attn.k"),
            Op::MatMul {
                weight: wk,
                x: normed,
                out: k,
            },
        );
        graph.push(
            at("attn.v"),
            Op::MatMul {
                weight: wv,
                x: normed,
                out: v,
            },
        );
        graph.push(
            at("attn.rope_q"),
            Op::Rope {
                x: q,
                heads: config.heads,
                head_dim: config.head_dim,
                theta: config.rope_theta,
            },
        );
        graph.push(
            at("attn.rope_k"),
            Op::Rope {
                x: k,
                heads: config.kv_heads,
                head_dim: config.head_dim,
                theta: config.rope_theta,
            },
        );
        graph.push(
            at("attn.core"),
            Op::Attention {
                q,
                k,
                v,
                layer,
                heads: config.heads,
                kv_heads: config.kv_heads,
                head_dim: config.head_dim,
                out: attn_out,
            },
        );
        graph.push(
            at("attn.out"),
            Op::MatMul {
                weight: wo,
                x: attn_out,
                out: proj,
            },
        );
        graph.push(at("attn.residual"), Op::AddInplace { dst: x, src: proj });

        graph.push(
            at("ffn_norm"),
            Op::RmsNorm {
                x,
                weight: ffn_norm,
                eps: config.eps,
                out: normed,
            },
        );
        graph.push(
            at("ffn.gate"),
            Op::MatMul {
                weight: w_gate,
                x: normed,
                out: gate,
            },
        );
        graph.push(
            at("ffn.up"),
            Op::MatMul {
                weight: w_up,
                x: normed,
                out: up,
            },
        );
        graph.push(at("ffn.act"), Op::SiluMul { gate, up, out: act });
        graph.push(
            at("ffn.down"),
            Op::MatMul {
                weight: w_down,
                x: act,
                out: ffn_out,
            },
        );
        graph.push(
            at("ffn.residual"),
            Op::AddInplace {
                dst: x,
                src: ffn_out,
            },
        );
    }

    graph.push(
        "final_norm",
        Op::RmsNorm {
            x,
            weight: final_norm,
            eps: config.eps,
            out: normed,
        },
    );
    graph.push(
        "lm_head",
        Op::MatMul {
            weight: lm_head,
            x: normed,
            out: logits,
        },
    );

    graph
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::{DenseCache, Executor};

    #[test]
    fn graph_validates_and_keeps_the_arena_small() {
        let config = ReferenceConfig::tiny();
        let graph = dense_attention(&config);
        let executor = Executor::new(graph).unwrap();
        assert!(
            executor.arena_len() < executor.graph().scratch_naive_len(),
            "arena {} should reuse storage below the naive sum {}",
            executor.arena_len(),
            executor.graph().scratch_naive_len()
        );
        let output = executor
            .graph()
            .buffers()
            .iter()
            .find(|spec| spec.role == BufferRole::Output)
            .unwrap();
        assert_eq!(output.len, config.vocab);
    }

    #[test]
    fn executor_matches_the_reference_transformer_token_by_token() {
        let config = ReferenceConfig::tiny();
        let seed = 0x5EED_u64;
        let tokens = [3u32, 17, 42, 5];
        // Two instances with the same seed have identical weights; the first
        // is advanced for reference logits, the second only lends its slices.
        let mut reference = oxide_models::ReferenceModel::random(config, 8, seed).unwrap();
        let want: Vec<Vec<f32>> = tokens
            .iter()
            .map(|token| reference.forward(*token).unwrap())
            .collect();
        let lender = oxide_models::ReferenceModel::random(config, 8, seed).unwrap();
        let views = lender.weight_views();
        let mut executor = Executor::new(dense_attention(&config)).unwrap();
        let mut cache = DenseCache::new(config.layers, config.kv_heads * config.head_dim, 8);

        for (position, token) in tokens.iter().enumerate() {
            let token = *token;
            let got = executor.execute(&views, token, &mut cache).unwrap();
            assert_eq!(got.len(), want[position].len());
            let mut worst = 0.0f32;
            for (a, b) in got.iter().zip(&want[position]) {
                worst = worst.max((a - b).abs());
            }
            assert!(worst < 1e-5, "token {token}: worst delta {worst}");
            assert_eq!(cache.len(), position + 1);
        }
    }

    #[test]
    fn greedy_continuation_matches_the_reference_model() {
        let config = ReferenceConfig::tiny();
        let prompt = [1u32, 2, 3];
        let mut reference = oxide_models::ReferenceModel::random(config, 16, 7).unwrap();
        let want = reference.generate_greedy(&prompt, 6, None).unwrap();
        let lender = oxide_models::ReferenceModel::random(config, 16, 7).unwrap();
        let views = lender.weight_views();
        let mut executor = Executor::new(dense_attention(&config)).unwrap();
        let mut cache = DenseCache::new(config.layers, config.kv_heads * config.head_dim, 16);

        let mut logits = Vec::new();
        for &token in &prompt {
            logits = executor.execute(&views, token, &mut cache).unwrap();
        }
        let mut got = Vec::new();
        for _ in 0..6 {
            let next = argmax(&logits);
            got.push(next);
            logits = executor.execute(&views, next, &mut cache).unwrap();
        }
        assert_eq!(got, want);
    }

    fn argmax(values: &[f32]) -> u32 {
        let mut best = 0usize;
        for (index, value) in values.iter().enumerate() {
            if *value > values[best] {
                best = index;
            }
        }
        best as u32
    }
}
