use std::path::PathBuf;

use oxide_engine::qwen4::Qwen4Model;

const HIDDEN: usize = 8;
const LAYERS: usize = 2;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 4;
const GDN_KEY_HEADS: usize = 1;
const GDN_VALUE_HEADS: usize = 2;
const GDN_KEY_DIM: usize = 4;
const GDN_VALUE_DIM: usize = 4;
const GDN_CONV: usize = 2;
const EXPERTS: usize = 2;
const TOP_K: usize = 1;
const MOE: usize = 4;
const SHARED: usize = 4;
const HC: usize = 2;
const HC_LOWRANK: usize = 4;
const PLE_EMBED: usize = 16;
const PLE_HEAD_COLS: usize = 1;
const PLE_VOCAB: usize = 8;
const TAPS: usize = 4;
const VOCAB: usize = 16;

fn string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

enum Meta {
    U32(u32),
    F32(f32),
    Str(&'static str),
    U32Array(Vec<u32>),
    StrArray(Vec<&'static str>),
}

struct Builder {
    meta: Vec<(String, Meta)>,
    tensors: Vec<(String, Vec<u64>, Vec<u8>)>,
}

impl Builder {
    fn new() -> Self {
        Self {
            meta: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn u32(&mut self, key: &str, value: u32) {
        self.meta.push((key.to_string(), Meta::U32(value)));
    }

    fn f32(&mut self, key: &str, value: f32) {
        self.meta.push((key.to_string(), Meta::F32(value)));
    }

    fn text(&mut self, key: &str, value: &'static str) {
        self.meta.push((key.to_string(), Meta::Str(value)));
    }

    fn array(&mut self, key: &str, value: Vec<u32>) {
        self.meta.push((key.to_string(), Meta::U32Array(value)));
    }

    fn strings(&mut self, key: &str, value: Vec<&'static str>) {
        self.meta.push((key.to_string(), Meta::StrArray(value)));
    }

    fn tensor(&mut self, name: &str, dims: &[u64]) {
        let elements = dims.iter().product::<u64>() as usize;
        let mut bytes = Vec::with_capacity(elements * 4);
        let seed = name
            .bytes()
            .fold(0usize, |acc, byte| acc.wrapping_mul(31) + usize::from(byte));
        for index in 0..elements {
            let value = (((seed + index * 7) % 19) as f32 - 9.0) * 0.01;
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        self.tensors.push((name.to_string(), dims.to_vec(), bytes));
    }

    fn write(self, path: &PathBuf) {
        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut at = 0usize;
        for (_, _, bytes) in &self.tensors {
            at = at.div_ceil(32) * 32;
            offsets.push(at as u64);
            at += bytes.len();
        }
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&(self.meta.len() as u64).to_le_bytes());
        for (key, value) in &self.meta {
            string(&mut header, key);
            match value {
                Meta::U32(v) => {
                    header.extend_from_slice(&4u32.to_le_bytes());
                    header.extend_from_slice(&v.to_le_bytes());
                }
                Meta::F32(v) => {
                    header.extend_from_slice(&6u32.to_le_bytes());
                    header.extend_from_slice(&v.to_le_bytes());
                }
                Meta::Str(v) => {
                    header.extend_from_slice(&8u32.to_le_bytes());
                    string(&mut header, v);
                }
                Meta::U32Array(values) => {
                    header.extend_from_slice(&9u32.to_le_bytes());
                    header.extend_from_slice(&4u32.to_le_bytes());
                    header.extend_from_slice(&(values.len() as u64).to_le_bytes());
                    for value in values {
                        header.extend_from_slice(&value.to_le_bytes());
                    }
                }
                Meta::StrArray(values) => {
                    header.extend_from_slice(&9u32.to_le_bytes());
                    header.extend_from_slice(&8u32.to_le_bytes());
                    header.extend_from_slice(&(values.len() as u64).to_le_bytes());
                    for value in values {
                        string(&mut header, value);
                    }
                }
            }
        }
        for ((name, dims, _), offset) in self.tensors.iter().zip(&offsets) {
            string(&mut header, name);
            header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in dims {
                header.extend_from_slice(&dim.to_le_bytes());
            }
            header.extend_from_slice(&0u32.to_le_bytes());
            header.extend_from_slice(&offset.to_le_bytes());
        }
        while header.len() % 32 != 0 {
            header.push(0);
        }
        for ((_, _, bytes), offset) in self.tensors.iter().zip(&offsets) {
            let target = header.len() + *offset as usize;
            if header.len() < target {
                header.resize(target, 0);
            }
            header.extend_from_slice(bytes);
        }
        std::fs::write(path, header).unwrap();
    }
}

fn build_tiny(path: &PathBuf) {
    let mut b = Builder::new();
    b.text("general.architecture", "qwen4exp");
    b.u32("qwen4exp.embedding_length", HIDDEN as u32);
    b.u32("qwen4exp.block_count", LAYERS as u32);
    b.u32("qwen4exp.context_length", 128);
    b.u32("qwen4exp.attention.head_count", HEADS as u32);
    b.u32("qwen4exp.attention.head_count_kv", KV_HEADS as u32);
    b.u32("qwen4exp.attention.key_length", HEAD_DIM as u32);
    b.u32("qwen4exp.attention.value_length", HEAD_DIM as u32);
    b.f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    b.array("qwen4exp.attention.compress_ratios", vec![0, 4]);
    b.u32("qwen4exp.full_attention_interval", 2);
    b.f32("qwen4exp.rope.freq_base", 10_000.0);
    b.u32("qwen4exp.rope.dimension_count", HEAD_DIM as u32);
    b.u32("qwen4exp.ssm.group_count", GDN_KEY_HEADS as u32);
    b.u32("qwen4exp.ssm.time_step_rank", GDN_VALUE_HEADS as u32);
    b.u32(
        "qwen4exp.ssm.inner_size",
        (GDN_VALUE_HEADS * GDN_VALUE_DIM) as u32,
    );
    b.u32("qwen4exp.ssm.state_size", GDN_KEY_DIM as u32);
    b.u32("qwen4exp.ssm.conv_kernel", GDN_CONV as u32);
    b.u32("qwen4exp.expert_count", EXPERTS as u32);
    b.u32("qwen4exp.expert_used_count", TOP_K as u32);
    b.u32("qwen4exp.expert_feed_forward_length", MOE as u32);
    b.u32("qwen4exp.expert_shared_feed_forward_length", SHARED as u32);
    b.u32("qwen4exp.hyper_connection.count", HC as u32);
    b.u32("qwen4exp.hyper_connection.low_rank", HC_LOWRANK as u32);
    b.u32(
        "qwen4exp.embedding_length_per_layer_input",
        PLE_HEAD_COLS as u32,
    );
    b.u32("qwen4exp.ple.ngram_size", 2);
    b.u32("qwen4exp.ple.heads_per_ngram", 8);
    b.u32("qwen4exp.ple.conv_kernel", TAPS as u32);
    b.array("qwen4exp.ple.layers", vec![1]);
    b.u32("qwen4exp.ple.eos_token_id", (VOCAB - 1) as u32);
    b.text("tokenizer.ggml.model", "gpt2");
    b.text("tokenizer.ggml.pre", "qwen2");
    b.u32("tokenizer.ggml.eos_token_id", 2);
    let mut tokens = vec!["<|im_start|>", "<|im_end|>", "<|endoftext|>", "a"];
    let names = ["b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m"];
    tokens.extend(names);
    b.strings("tokenizer.ggml.tokens", tokens);

    b.tensor("token_embd.weight", &[HIDDEN as u64, VOCAB as u64]);
    b.tensor("output.weight", &[HIDDEN as u64, VOCAB as u64]);
    b.tensor(
        "per_layer_token_embd.weight",
        &[PLE_HEAD_COLS as u64, (PLE_VOCAB * 16) as u64],
    );
    b.tensor("output_hc_norm.weight", &[(HIDDEN * HC) as u64]);
    b.tensor(
        "output_hc_down.weight",
        &[(HIDDEN * HC) as u64, HC_LOWRANK as u64],
    );
    b.tensor(
        "output_hc_up.weight",
        &[HC_LOWRANK as u64, (HIDDEN * HC) as u64],
    );

    for layer in 0..LAYERS {
        let p = format!("blk.{layer}");
        let hc_width = HIDDEN * HC;
        for hc in ["hc_attn", "hc_ffn"] {
            b.tensor(&format!("{p}.{hc}_norm.weight"), &[hc_width as u64]);
            b.tensor(
                &format!("{p}.{hc}_down_inject.weight"),
                &[hc_width as u64, (HC_LOWRANK + HC) as u64],
            );
            b.tensor(
                &format!("{p}.{hc}_up.weight"),
                &[HC_LOWRANK as u64, hc_width as u64],
            );
        }
        if layer % 2 == 0 {
            let conv_dim = GDN_KEY_HEADS * GDN_KEY_DIM * 2 + GDN_VALUE_HEADS * GDN_VALUE_DIM;
            let gdn_value = GDN_VALUE_HEADS * GDN_VALUE_DIM;
            b.tensor(
                &format!("{p}.attn_qkv_gate.weight"),
                &[HIDDEN as u64, (conv_dim + gdn_value) as u64],
            );
            b.tensor(
                &format!("{p}.ssm_beta_alpha.weight"),
                &[HIDDEN as u64, (GDN_VALUE_HEADS * 2) as u64],
            );
            b.tensor(
                &format!("{p}.ssm_out.weight"),
                &[gdn_value as u64, HIDDEN as u64],
            );
            b.tensor(
                &format!("{p}.ssm_conv1d.weight"),
                &[GDN_CONV as u64, conv_dim as u64],
            );
            b.tensor(&format!("{p}.ssm_a"), &[GDN_VALUE_HEADS as u64]);
            b.tensor(&format!("{p}.ssm_dt.bias"), &[GDN_VALUE_HEADS as u64]);
            b.tensor(&format!("{p}.ssm_norm.weight"), &[GDN_VALUE_DIM as u64]);
        } else {
            let q_rows = HEADS * HEAD_DIM * 2;
            b.tensor(
                &format!("{p}.attn_q.weight"),
                &[HIDDEN as u64, q_rows as u64],
            );
            b.tensor(
                &format!("{p}.attn_k.weight"),
                &[HIDDEN as u64, (KV_HEADS * HEAD_DIM) as u64],
            );
            b.tensor(
                &format!("{p}.attn_v.weight"),
                &[HIDDEN as u64, (KV_HEADS * HEAD_DIM) as u64],
            );
            b.tensor(
                &format!("{p}.attn_output.weight"),
                &[(HEADS * HEAD_DIM) as u64, HIDDEN as u64],
            );
            b.tensor(&format!("{p}.attn_q_norm.weight"), &[HEAD_DIM as u64]);
            b.tensor(&format!("{p}.attn_k_norm.weight"), &[HEAD_DIM as u64]);

            b.tensor(
                &format!("{p}.ple_key.weight"),
                &[PLE_EMBED as u64, (HIDDEN * HC) as u64],
            );
            b.tensor(
                &format!("{p}.ple_value.weight"),
                &[PLE_EMBED as u64, HIDDEN as u64],
            );
            b.tensor(&format!("{p}.ple_norm_key.weight"), &[(HIDDEN * HC) as u64]);
            b.tensor(
                &format!("{p}.ple_norm_query.weight"),
                &[(HIDDEN * HC) as u64],
            );
            b.tensor(
                &format!("{p}.ple_norm_conv.weight"),
                &[(HIDDEN * HC) as u64],
            );
            b.tensor(
                &format!("{p}.ple_conv1d.weight"),
                &[TAPS as u64, (HIDDEN * HC) as u64],
            );
        }
        b.tensor(
            &format!("{p}.ffn_gate_inp.weight"),
            &[HIDDEN as u64, EXPERTS as u64],
        );
        b.tensor(&format!("{p}.ffn_gate_inp_shexp.weight"), &[HIDDEN as u64]);
        b.tensor(
            &format!("{p}.ffn_gate_shexp.weight"),
            &[HIDDEN as u64, SHARED as u64],
        );
        b.tensor(
            &format!("{p}.ffn_up_shexp.weight"),
            &[HIDDEN as u64, SHARED as u64],
        );
        b.tensor(
            &format!("{p}.ffn_down_shexp.weight"),
            &[SHARED as u64, HIDDEN as u64],
        );
        b.tensor(
            &format!("{p}.ffn_gate_exps.weight"),
            &[HIDDEN as u64, MOE as u64, EXPERTS as u64],
        );
        b.tensor(
            &format!("{p}.ffn_up_exps.weight"),
            &[HIDDEN as u64, MOE as u64, EXPERTS as u64],
        );
        b.tensor(
            &format!("{p}.ffn_down_exps.weight"),
            &[MOE as u64, HIDDEN as u64, EXPERTS as u64],
        );
    }
    b.write(path);
}

#[test]
fn tiny_qwen4_gguf_loads_and_runs_host_path() {
    if oxide_metal::Device::system_default().is_err() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("oxide-qwen4-gguf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    build_tiny(&path);
    let file = oxide_io::GgufFile::open(&path).expect("open GGUF");
    let tokenizer = oxide_io::Tokenizer::from_gguf(&file).expect("GGUF tokenizer");
    assert_eq!(tokenizer.encode("a").expect("encode"), vec![3]);
    assert_eq!(tokenizer.decode_lossy(&[3]), "a");
    let mut model = Qwen4Model::load(&path).expect("load GGUF");
    let logits = model.forward_host(0).expect("forward GGUF");
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|value| value.is_finite()));
    let _ = std::fs::remove_dir_all(&dir);
}
