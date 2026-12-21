//! Independent QSA kernel floor: absolute-block pooling, top-block selection
//! with ties and partial tails, and selected-KV attention against a CPU
//! reference written from the checkpoint semantics.

use oxide_metal::{Buffer, Device, Library};

const RATIO: usize = 4;
const QSA_HEADS: usize = 4;
const QSA_DIM: usize = 128;
const QSA_WIDTH: usize = (QSA_HEADS + 1) * QSA_DIM;
const ROTARY_PAIRS: usize = 32;
const THETA: f32 = 10_000_000.0;
const EPS: f32 = 1e-6;

fn device() -> Option<Device> {
    if oxide_kernels::METALLIB.is_none() {
        eprintln!("no metallib (Metal toolchain missing); skipping");
        return None;
    }
    match Device::system_default() {
        Ok(device) => Some(device),
        Err(error) => {
            eprintln!("no Metal device ({error}); skipping");
            None
        }
    }
}

fn values(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn upload(device: &Device, bytes: &[u8]) -> Buffer {
    let mut buffer = device.allocate(bytes.len().max(16)).expect("allocate");
    buffer.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    buffer
}

fn upload_f32(device: &Device, values: &[f32]) -> Buffer {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    upload(device, &bytes)
}

fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | u16::from(frac != 0);
    }
    if exp == 0 {
        return sign;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = ((frac | 0x80_0000) >> ((14 - e).clamp(1, 24) as u32)) as u16;
        return sign | m;
    }
    let mut h = ((e as u16) << 10) | ((frac >> 13) as u16);
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1;
    }
    sign | h
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x3ff);
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 15 + 1;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn round_half(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|&value| f16_to_f32(f32_to_f16(value)))
        .collect()
}

fn upload_half(device: &Device, values: &[f32]) -> Buffer {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| f32_to_f16(*value).to_le_bytes())
        .collect();
    upload(device, &bytes)
}

fn upload_u32(device: &Device, values: &[u32]) -> Buffer {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    upload(device, &bytes)
}

fn read_half(buffer: &Buffer, count: usize) -> Vec<f32> {
    buffer.as_slice()[..count * 2]
        .chunks_exact(2)
        .map(|chunk| f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])))
        .collect()
}

fn read_f32(buffer: &Buffer, count: usize) -> Vec<f32> {
    buffer.as_slice()[..count * 4]
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn read_u32(buffer: &Buffer, count: usize) -> Vec<u32> {
    buffer.as_slice()[..count * 4]
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn rms_head(values: &mut [f32], weight: &[f32]) {
    let sum: f32 = values.iter().map(|value| value * value).sum();
    let scale = 1.0 / (sum / values.len() as f32 + EPS).sqrt();
    for (value, weight) in values.iter_mut().zip(weight) {
        *value = *value * scale * weight;
    }
}

fn rotate_head(values: &mut [f32], position: usize) {
    let mut rotated = values.to_vec();
    for pair in 0..ROTARY_PAIRS {
        let frequency = THETA.powf(2.0 * pair as f32 / (2 * ROTARY_PAIRS) as f32);
        let angle = position as f32 / frequency;
        let (sine, cosine) = (angle.sin(), angle.cos());
        let first = values[pair];
        let second = values[pair + ROTARY_PAIRS];
        rotated[pair] = first * cosine - second * sine;
        rotated[pair + ROTARY_PAIRS] = second * cosine + first * sine;
    }
    values.copy_from_slice(&rotated);
}

fn prepared_queries_ref(qk: &[f32], q_norm: &[f32], positions: &[usize]) -> Vec<f32> {
    let rows = positions.len();
    let mut out = vec![0.0f32; rows * QSA_HEADS * QSA_DIM];
    for row in 0..rows {
        for head in 0..QSA_HEADS {
            let mut values = qk
                [row * QSA_WIDTH + head * QSA_DIM..row * QSA_WIDTH + (head + 1) * QSA_DIM]
                .to_vec();
            rms_head(&mut values, q_norm);
            rotate_head(&mut values, positions[row]);
            let at = (row * QSA_HEADS + head) * QSA_DIM;
            out[at..at + QSA_DIM].copy_from_slice(&values);
        }
    }
    out
}

fn pooled_blocks_ref(raw_keys: &[f32], k_norm: &[f32], blocks: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; blocks * QSA_DIM];
    for block in 0..blocks {
        let mut values = vec![0.0f32; QSA_DIM];
        for token in 0..RATIO {
            let src = (block * RATIO + token) * QSA_DIM;
            for dim in 0..QSA_DIM {
                values[dim] += raw_keys[src + dim];
            }
        }
        for value in &mut values {
            *value /= RATIO as f32;
        }
        rms_head(&mut values, k_norm);
        rotate_head(&mut values, block * RATIO);
        out[block * QSA_DIM..(block + 1) * QSA_DIM].copy_from_slice(&values);
    }
    out
}

fn score_row_ref(query: &[f32], keys: &[f32], blocks: usize) -> Vec<f32> {
    let divisor = (QSA_DIM as f32).sqrt();
    let mut scores = vec![0.0f32; blocks];
    for block in 0..blocks {
        let mut sum = 0.0f32;
        for head in 0..QSA_HEADS {
            let q = &query[head * QSA_DIM..(head + 1) * QSA_DIM];
            let k = &keys[block * QSA_DIM..(block + 1) * QSA_DIM];
            let mut dot = 0.0f32;
            for dim in 0..QSA_DIM {
                dot += q[dim] * k[dim];
            }
            sum += dot.max(0.0);
        }
        scores[block] = sum / divisor;
    }
    scores
}

fn select_mask_ref(scores: &[f32], lengths: &[u32], top: usize, words: usize) -> Vec<u32> {
    let mut bitmap = vec![0u32; lengths.len() * words];
    for (row, &length) in lengths.iter().enumerate() {
        let count = (length as usize / RATIO).min(words * 32);
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|a, b| {
            scores[row * words * 32 + *b]
                .total_cmp(&scores[row * words * 32 + *a])
                .then_with(|| a.cmp(b))
        });
        order.truncate(top.min(count));
        for block in order {
            bitmap[row * words + block / 32] |= 1u32 << (block % 32);
        }
        // The incomplete current block is attended as the tail.
        if length as usize % RATIO != 0 && count < words * 32 {
            bitmap[row * words + count / 32] |= 1u32 << (count % 32);
        }
    }
    bitmap
}

fn selected_tokens(length: u32, bitmap_row: &[u32]) -> Vec<usize> {
    let mut tokens = Vec::new();
    for (word_index, &word) in bitmap_row.iter().enumerate() {
        for block in 0..32usize {
            if (word >> block) & 1 == 0 {
                continue;
            }
            for offset in 0..RATIO {
                let key = (word_index * 32 + block) * RATIO + offset;
                if key < length as usize {
                    tokens.push(key);
                }
            }
        }
    }
    tokens
}

#[allow(clippy::too_many_arguments)]
fn attention_ref(
    qn: &[f32],
    gate: &[f32],
    keys: &[f32],
    values: &[f32],
    lengths: &[u32],
    bitmap: &[u32],
    rows: usize,
    heads: usize,
    kv_heads: usize,
) -> Vec<f32> {
    let dim = 256usize;
    let kv_dim = kv_heads * dim;
    let q_width = heads * dim;
    let gate_stride = q_width * 2;
    let scale = 1.0 / (dim as f32).sqrt();
    let mut out = vec![0.0f32; rows * q_width];
    let words = bitmap.len() / rows;
    for row in 0..rows {
        for head in 0..heads {
            let kv_head = head / (heads / kv_heads);
            let keys_at = selected_tokens(lengths[row], &bitmap[row * words..(row + 1) * words]);
            let mut scores = Vec::with_capacity(keys_at.len());
            let mut top = f32::NEG_INFINITY;
            for &key in &keys_at {
                let q = &qn[row * q_width + head * dim..row * q_width + (head + 1) * dim];
                let k = &keys[key * kv_dim + kv_head * dim..key * kv_dim + (kv_head + 1) * dim];
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += q[d] * k[d];
                }
                let score = dot * scale;
                scores.push(score);
                top = top.max(score);
            }
            let mut total = 0.0f32;
            for score in &mut scores {
                *score = (*score - top).exp();
                total += *score;
            }
            for d in 0..dim {
                let mut acc = 0.0f32;
                for (key, weight) in keys_at.iter().zip(&scores) {
                    acc += *weight / total * values[key * kv_dim + kv_head * dim + d];
                }
                let g = gate[row * gate_stride + head * dim * 2 + dim + d];
                out[row * q_width + head * dim + d] = acc / (1.0 + (-g).exp());
            }
        }
    }
    out
}

fn pipeline(device: &Device, library: &Library, name: &str) -> oxide_metal::ComputePipeline {
    device
        .cached_pipeline(library, name)
        .unwrap_or_else(|error| panic!("pipeline {name}: {error}"))
}

#[test]
fn qsa_pooling_is_absolute_and_keeps_the_open_block_ring() {
    let Some(device) = device() else {
        return;
    };
    let library = oxide_ops::quant_kernels::shader_library(&device).expect("shader library");
    let queue = device.cached_queue().expect("queue");
    let pipeline = pipeline(&device, &library, "qsa_pool_keys");
    let k_norm = values(QSA_DIM, 9)
        .into_iter()
        .map(|v| v.abs() + 0.5)
        .collect::<Vec<_>>();
    let tokens = 11usize;
    let qk = values(tokens * QSA_WIDTH, 17);
    let blocks = tokens / RATIO;
    let mut block_keys = device.allocate(4 * QSA_DIM * 2).expect("block keys");
    block_keys.as_mut_slice().fill(0);
    let mut open = device.allocate((RATIO - 1) * QSA_DIM * 4).expect("open");
    open.as_mut_slice().fill(0);
    let norm = upload_f32(&device, &k_norm);
    // Three chunks: 0..7 completes block 0, 7..8 completes block 1 from the
    // ring, and 8..11 leaves a partial block open.
    let chunks = [(0usize, 7usize), (7, 1), (8, 3)];
    let command = queue.command_buffer().expect("command");
    {
        let encoder = command.compute().expect("compute");
        encoder.set_pipeline(&pipeline);
        for &(first, rows) in &chunks {
            let chunk_qk: Vec<f32> = qk[first * QSA_WIDTH..(first + rows) * QSA_WIDTH].to_vec();
            let qk_buffer = upload_f32(&device, &chunk_qk);
            let positions = upload_u32(&device, &[first as u32]);
            let params = upload_u32(
                &device,
                &[
                    rows as u32,
                    QSA_WIDTH as u32,
                    (QSA_HEADS * QSA_DIM) as u32,
                    QSA_DIM as u32,
                    RATIO as u32,
                    ROTARY_PAIRS as u32,
                    THETA.to_bits(),
                    EPS.to_bits(),
                ],
            );
            encoder.set_buffer(&qk_buffer, 0, 0).unwrap();
            encoder.set_buffer(&norm, 0, 1).unwrap();
            encoder.set_buffer(&block_keys, 0, 2).unwrap();
            encoder.set_buffer(&params, 0, 3).unwrap();
            encoder.set_buffer(&positions, 0, 4).unwrap();
            encoder.set_buffer(&open, 0, 5).unwrap();
            encoder.dispatch([rows.div_ceil(RATIO) + 1, 1, 1], [QSA_DIM, 1, 1]);
        }
    }
    command.commit();
    command.wait_until_completed();
    command.check().expect("pool completes");
    let got = read_half(&block_keys, blocks * QSA_DIM);
    let raw_keys: Vec<f32> = (0..blocks * RATIO)
        .flat_map(|token| {
            qk[token * QSA_WIDTH + QSA_HEADS * QSA_DIM
                ..token * QSA_WIDTH + QSA_HEADS * QSA_DIM + QSA_DIM]
                .to_vec()
        })
        .collect();
    let want = pooled_blocks_ref(&raw_keys, &k_norm, blocks);
    let want: Vec<f32> = round_half(&want);
    let mut worst = 0.0f32;
    for (a, b) in got.iter().zip(&want) {
        worst = worst.max((a - b).abs());
    }
    assert!(worst < 2e-3, "pooled block worst {worst}");
}

#[test]
fn qsa_prepare_queries_matches_norm_and_partial_rope() {
    let Some(device) = device() else {
        return;
    };
    let library = oxide_ops::quant_kernels::shader_library(&device).expect("shader library");
    let queue = device.cached_queue().expect("queue");
    let pipeline = pipeline(&device, &library, "qsa_prepare_queries");
    let qk = values(3 * QSA_WIDTH, 23);
    let q_norm = values(QSA_DIM, 29)
        .into_iter()
        .map(|v| v.abs() + 0.5)
        .collect::<Vec<_>>();
    let positions = [0usize, 3, 7];
    let qk_buffer = upload_f32(&device, &qk);
    let norm = upload_f32(&device, &q_norm);
    let ready = device.allocate(3 * QSA_HEADS * QSA_DIM * 4).expect("ready");
    let pos = upload_u32(&device, &[0, 3, 7]);
    let params = upload_u32(
        &device,
        &[
            3,
            QSA_HEADS as u32,
            QSA_DIM as u32,
            QSA_WIDTH as u32,
            ROTARY_PAIRS as u32,
            THETA.to_bits(),
            EPS.to_bits(),
        ],
    );
    let command = queue.command_buffer().expect("command");
    {
        let encoder = command.compute().expect("compute");
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&qk_buffer, 0, 0).unwrap();
        encoder.set_buffer(&norm, 0, 1).unwrap();
        encoder.set_buffer(&ready, 0, 2).unwrap();
        encoder.set_buffer(&params, 0, 3).unwrap();
        encoder.set_buffer(&pos, 0, 4).unwrap();
        encoder.dispatch([3, 1, 1], [QSA_HEADS * QSA_DIM, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check().expect("prepare completes");
    let got = read_f32(&ready, 3 * QSA_HEADS * QSA_DIM);
    let want = prepared_queries_ref(&qk, &q_norm, &positions);
    let mut worst = 0.0f32;
    for (a, b) in got.iter().zip(&want) {
        worst = worst.max((a - b).abs());
    }
    assert!(worst < 5e-4, "prepared query worst {worst}");
}

#[test]
fn qsa_selection_handles_ties_tails_and_short_rows() {
    let Some(device) = device() else {
        return;
    };
    let library = oxide_ops::quant_kernels::shader_library(&device).expect("shader library");
    let queue = device.cached_queue().expect("queue");
    let score_pipeline = pipeline(&device, &library, "qsa_score_rows");
    let select_pipeline = pipeline(&device, &library, "qsa_select_rows");
    let words = 1usize;
    let max_blocks = 32usize;
    let rows = 8usize;
    let mut keys = vec![0.0f32; max_blocks * QSA_DIM];
    keys[..8 * QSA_DIM].copy_from_slice(&round_half(&values(8 * QSA_DIM, 31)));
    let mut queries = values(rows * QSA_HEADS * QSA_DIM, 37);
    // Last row is the zero-query row: all block scores tie at zero.
    for value in &mut queries[(rows - 1) * QSA_HEADS * QSA_DIM..] {
        *value = 0.0;
    }
    let lengths = vec![4u32, 8, 9, 12, 16, 20, 32, 34];
    let key_buffer = upload_half(&device, &keys);
    let q_buffer = upload_f32(&device, &queries);
    let scores = device.allocate(rows * max_blocks * 4).expect("scores");
    let lengths_buffer = upload_u32(&device, &lengths);
    let bitmap = device.allocate(rows * words * 4).expect("bitmap");
    let score_params = upload_u32(
        &device,
        &[
            0,
            rows as u32,
            max_blocks as u32,
            rows as u32,
            QSA_HEADS as u32,
            QSA_DIM as u32,
            RATIO as u32,
        ],
    );
    let top = 3u32;
    let select_params = upload_u32(
        &device,
        &[
            rows as u32,
            max_blocks as u32,
            top,
            words as u32,
            RATIO as u32,
            0,
        ],
    );
    let command = queue.command_buffer().expect("command");
    {
        let encoder = command.compute().expect("compute");
        encoder.set_pipeline(&score_pipeline);
        encoder.set_buffer(&q_buffer, 0, 0).unwrap();
        encoder.set_buffer(&key_buffer, 0, 1).unwrap();
        encoder.set_buffer(&scores, 0, 2).unwrap();
        encoder.set_buffer(&score_params, 0, 3).unwrap();
        encoder.set_buffer(&lengths_buffer, 0, 4).unwrap();
        encoder.set_threadgroup_memory(16384, 0);
        encoder.dispatch([1, 1, 1], [128, 1, 1]);
        encoder.set_pipeline(&select_pipeline);
        encoder.set_buffer(&scores, 0, 0).unwrap();
        encoder.set_buffer(&lengths_buffer, 0, 1).unwrap();
        encoder.set_buffer(&bitmap, 0, 2).unwrap();
        encoder.set_buffer(&select_params, 0, 3).unwrap();
        encoder.set_threadgroup_memory(1024, 0);
        encoder.dispatch([rows, 1, 1], [256, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check().expect("selection completes");
    let got_scores = read_f32(&scores, rows * max_blocks);
    let got_bitmap = read_u32(&bitmap, rows * words);
    // Score parity against the independent CPU dot product for the valid blocks.
    let mut worst = 0.0f32;
    for row in 0..rows {
        let valid = (lengths[row] as usize / RATIO).min(max_blocks);
        let want = score_row_ref(
            &queries[row * QSA_HEADS * QSA_DIM..(row + 1) * QSA_HEADS * QSA_DIM],
            &keys,
            valid,
        );
        for block in 0..valid {
            worst = worst.max((got_scores[row * max_blocks + block] - want[block]).abs());
        }
    }
    assert!(worst < 2e-3, "score worst {worst}");
    // Selection is checked against the GPU score rows so only selector logic is gated.
    let want_bitmap = select_mask_ref(
        &(0..rows)
            .flat_map(|row| {
                let mut padded = vec![0.0f32; max_blocks];
                padded[..max_blocks]
                    .copy_from_slice(&got_scores[row * max_blocks..(row + 1) * max_blocks]);
                padded
            })
            .collect::<Vec<_>>(),
        &lengths,
        top as usize,
        words,
    );
    assert_eq!(got_bitmap, want_bitmap, "bitmap mismatch");
    assert_eq!(
        got_bitmap[0] & 0b1,
        0b1,
        "short row selects every complete block"
    );
    assert_eq!(got_bitmap[2] & (1 << 2), 1 << 2, "partial tail bit is set");
    assert_eq!(
        got_bitmap[rows - 1] & 0b111,
        0b111,
        "zero-score tie takes the lowest block ids"
    );
    assert_eq!(
        got_bitmap[rows - 1] & (1 << 8),
        1 << 8,
        "partial tail rides past the top block"
    );
}

#[test]
fn qsa_gather_attention_matches_reference_over_selected_blocks() {
    let Some(device) = device() else {
        return;
    };
    let library = oxide_ops::quant_kernels::shader_library(&device).expect("shader library");
    let queue = device.cached_queue().expect("queue");
    let pipeline = pipeline(&device, &library, "qsa_attn_gather_rows");
    let heads = 4usize;
    let kv_heads = 2usize;
    let dim = 256usize;
    let kv_dim = kv_heads * dim;
    let q_width = heads * dim;
    let gate_stride = q_width * 2;
    let tokens = 34usize;
    let rows = 8usize;
    let lengths = vec![4u32, 7, 9, 12, 16, 20, 32, 34];
    let bitmap = vec![
        0b0000_0001u32,
        0b0000_0011,
        0b0000_0111,
        0b0000_0101,
        0b0000_0011,
        0b0000_0110,
        0b0000_0001,
        0b0000_1001,
    ];
    let qn = values(rows * q_width, 41);
    let gate = values(rows * gate_stride, 43);
    let keys = round_half(&values(tokens * kv_dim, 47));
    let values_buf = round_half(&values(tokens * kv_dim, 53));
    let qn_buf = upload_f32(&device, &qn);
    let gate_buf = upload_f32(&device, &gate);
    let keys_buf = upload_half(&device, &keys);
    let values_buffer = upload_half(&device, &values_buf);
    let lengths_buf = upload_u32(&device, &lengths);
    let bitmap_buf = upload_u32(&device, &bitmap);
    let out = device.allocate(rows * q_width * 4).expect("out");
    let params = upload_u32(
        &device,
        &[
            dim as u32,
            heads as u32,
            kv_heads as u32,
            kv_dim as u32,
            q_width as u32,
            gate_stride as u32,
            rows as u32,
            RATIO as u32,
            1,
            0,
        ],
    );
    let command = queue.command_buffer().expect("command");
    {
        let encoder = command.compute().expect("compute");
        encoder.set_pipeline(&pipeline);
        encoder.set_buffer(&qn_buf, 0, 0).unwrap();
        encoder.set_buffer(&keys_buf, 0, 1).unwrap();
        encoder.set_buffer(&values_buffer, 0, 2).unwrap();
        encoder.set_buffer(&lengths_buf, 0, 3).unwrap();
        encoder.set_buffer(&bitmap_buf, 0, 4).unwrap();
        encoder.set_buffer(&gate_buf, 0, 5).unwrap();
        encoder.set_buffer(&out, 0, 6).unwrap();
        encoder.set_buffer(&params, 0, 7).unwrap();
        encoder.set_threadgroup_memory(8256, 0);
        encoder.dispatch([rows, heads, 1], [256, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check().expect("attention completes");
    let got = read_f32(&out, rows * q_width);
    let want = attention_ref(
        &qn,
        &gate,
        &keys,
        &values_buf,
        &lengths,
        &bitmap,
        rows,
        heads,
        kv_heads,
    );
    let mut worst = 0.0f32;
    for (a, b) in got.iter().zip(&want) {
        worst = worst.max((a - b).abs());
    }
    assert!(worst < 2e-4, "gather attention worst {worst}");
}

#[test]
fn qsa_split_attention_matches_reference() {
    let Some(device) = device() else {
        return;
    };
    let library = oxide_ops::quant_kernels::shader_library(&device).expect("shader library");
    let queue = device.cached_queue().expect("queue");
    let split = pipeline(&device, &library, "qsa_attn_gather_split");
    let merge = pipeline(&device, &library, "qsa_attn_merge_rows");
    let heads = 16usize;
    let kv_heads = 2usize;
    let dim = 256usize;
    let kv_dim = kv_heads * dim;
    let q_width = heads * dim;
    let gate_stride = q_width * 2;
    let tokens = 520usize;
    let rows = 1usize;
    let lengths = vec![502u32];
    let words = 4usize;
    let mut bitmap = vec![0u32; rows * words];
    // Model-like dense selection: every complete block plus the partial tail.
    for block in 0..126usize {
        bitmap[block / 32] |= 1u32 << (block % 32);
    }
    let qn = values(rows * q_width, 41);
    let gate = values(rows * gate_stride, 43);
    let keys = round_half(&values(tokens * kv_dim, 47));
    let values_buf = round_half(&values(tokens * kv_dim, 53));
    let qn_buf = upload_f32(&device, &qn);
    let gate_buf = upload_f32(&device, &gate);
    let keys_buf = upload_half(&device, &keys);
    let values_buffer = upload_half(&device, &values_buf);
    let lengths_buf = upload_u32(&device, &lengths);
    let bitmap_buf = upload_u32(&device, &bitmap);
    let partial_out = device.allocate(32 * heads * dim * 4).expect("partial");
    let partial_stats = device.allocate(32 * heads * 2 * 4).expect("stats");
    let out = device.allocate(rows * q_width * 4).expect("out");
    let params = upload_u32(
        &device,
        &[
            dim as u32,
            heads as u32,
            kv_heads as u32,
            kv_dim as u32,
            q_width as u32,
            gate_stride as u32,
            rows as u32,
            RATIO as u32,
            words as u32,
            0,
            32,
        ],
    );
    let mparams = upload_u32(
        &device,
        &[
            dim as u32,
            heads as u32,
            kv_heads as u32,
            q_width as u32,
            gate_stride as u32,
            rows as u32,
            32,
            RATIO as u32,
            words as u32,
            0,
        ],
    );
    let command = queue.command_buffer().expect("command");
    {
        let encoder = command.compute().expect("compute");
        encoder.set_pipeline(&split);
        encoder.set_buffer(&qn_buf, 0, 0).unwrap();
        encoder.set_buffer(&keys_buf, 0, 1).unwrap();
        encoder.set_buffer(&values_buffer, 0, 2).unwrap();
        encoder.set_buffer(&lengths_buf, 0, 3).unwrap();
        encoder.set_buffer(&bitmap_buf, 0, 4).unwrap();
        encoder.set_buffer(&partial_out, 0, 5).unwrap();
        encoder.set_buffer(&partial_stats, 0, 6).unwrap();
        encoder.set_buffer(&params, 0, 7).unwrap();
        encoder.set_threadgroup_memory(4640, 0);
        encoder.dispatch([32, kv_heads, 1], [256, 1, 1]);
        encoder.set_pipeline(&merge);
        encoder.set_buffer(&gate_buf, 0, 0).unwrap();
        encoder.set_buffer(&partial_out, 0, 1).unwrap();
        encoder.set_buffer(&partial_stats, 0, 2).unwrap();
        encoder.set_buffer(&out, 0, 3).unwrap();
        encoder.set_buffer(&mparams, 0, 4).unwrap();
        encoder.dispatch([1, heads, 1], [256, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check().expect("split attention completes");
    let got = read_f32(&out, rows * q_width);
    let want = attention_ref(
        &qn,
        &gate,
        &keys,
        &values_buf,
        &lengths,
        &bitmap,
        rows,
        heads,
        kv_heads,
    );
    let mut worst = 0.0f32;
    for (a, b) in got.iter().zip(&want) {
        worst = worst.max((a - b).abs());
    }
    assert!(worst < 2e-4, "split gather attention worst {worst}");
}

#[test]
fn flash_attention_history_splits_match_single() {
    let Some(device) = device() else {
        return;
    };
    let library = oxide_ops::quant_kernels::shader_library(&device).expect("shader library");
    let queue = device.cached_queue().expect("queue");
    let flash = pipeline(&device, &library, "q4_attn_flash_rows");
    let merge = pipeline(&device, &library, "q4_attn_flash_merge_rows");
    let rows = 32usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let dim = 256usize;
    let kv_dim = kv_heads * dim;
    let q_width = heads * dim;
    let full = q_width * 2;
    let tokens = 300usize;
    let qn = upload_f32(&device, &values(rows * q_width, 71));
    let gate = upload_f32(&device, &values(rows * full, 73));
    let keys = upload_half(&device, &round_half(&values(tokens * kv_dim, 79)));
    let values_buf = upload_half(&device, &round_half(&values(tokens * kv_dim, 83)));
    let lengths = upload_u32(&device, &vec![tokens as u32; rows]);
    let partial_out = device
        .allocate(2 * rows * q_width * 4)
        .expect("partial out");
    let partial_stats = device
        .allocate(2 * rows * heads * 2 * 4)
        .expect("partial stats");
    let out_single = device.allocate(rows * q_width * 4).expect("single out");
    let out_split = device.allocate(rows * q_width * 4).expect("split out");
    let params = |splits: u32| {
        upload_u32(
            &device,
            &[
                dim as u32,
                heads as u32,
                kv_heads as u32,
                kv_dim as u32,
                q_width as u32,
                q_width as u32,
                full as u32,
                rows as u32,
                splits,
            ],
        )
    };
    let single_params = params(1);
    let split_params = params(2);
    let command = queue.command_buffer().expect("command");
    {
        let encoder = command.compute().expect("compute");
        encoder.set_pipeline(&flash);
        encoder.set_buffer(&qn, 0, 0).unwrap();
        encoder.set_buffer(&gate, 0, 1).unwrap();
        encoder.set_buffer(&keys, 0, 2).unwrap();
        encoder.set_buffer(&values_buf, 0, 3).unwrap();
        encoder.set_buffer(&out_single, 0, 4).unwrap();
        encoder.set_buffer(&single_params, 0, 5).unwrap();
        encoder.set_buffer(&lengths, 0, 6).unwrap();
        encoder.set_buffer(&partial_out, 0, 7).unwrap();
        encoder.set_buffer(&partial_stats, 0, 8).unwrap();
        encoder.set_threadgroup_memory(16896, 0);
        encoder.dispatch([1, heads, 1], [128, 1, 1]);
    }
    {
        let encoder = command.compute().expect("compute");
        encoder.set_pipeline(&flash);
        encoder.set_buffer(&qn, 0, 0).unwrap();
        encoder.set_buffer(&gate, 0, 1).unwrap();
        encoder.set_buffer(&keys, 0, 2).unwrap();
        encoder.set_buffer(&values_buf, 0, 3).unwrap();
        encoder.set_buffer(&out_split, 0, 4).unwrap();
        encoder.set_buffer(&split_params, 0, 5).unwrap();
        encoder.set_buffer(&lengths, 0, 6).unwrap();
        encoder.set_buffer(&partial_out, 0, 7).unwrap();
        encoder.set_buffer(&partial_stats, 0, 8).unwrap();
        encoder.set_threadgroup_memory(16896, 0);
        encoder.dispatch([1, heads, 2], [128, 1, 1]);
    }
    {
        let encoder = command.compute().expect("compute");
        encoder.set_pipeline(&merge);
        encoder.set_buffer(&partial_out, 0, 0).unwrap();
        encoder.set_buffer(&partial_stats, 0, 1).unwrap();
        encoder.set_buffer(&gate, 0, 2).unwrap();
        encoder.set_buffer(&out_split, 0, 3).unwrap();
        encoder.set_buffer(&split_params, 0, 4).unwrap();
        encoder.dispatch([rows, heads, 1], [256, 1, 1]);
    }
    command.commit();
    command.wait_until_completed();
    command.check().expect("flash attention completes");
    let single = read_f32(&out_single, rows * q_width);
    let split = read_f32(&out_split, rows * q_width);
    let mut worst = 0.0f32;
    for (a, b) in single.iter().zip(&split) {
        worst = worst.max((a - b).abs());
    }
    assert!(worst < 2e-4, "split flash attention worst {worst}");
}
