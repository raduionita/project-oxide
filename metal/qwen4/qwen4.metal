// Qwen4 decode step: every elementwise, routing and recurrence stage of one
// token, shaped for a single command buffer. The projections reuse `gemv_q4`;
// these kernels cover the parts that used to round-trip through the CPU.
//
// Constants ride in a bound `uint` buffer (`[[buffer(7)]]`) rather than inline
// bytes, because an indirect command buffer cannot set bytes inline. Floats are
// stored as their bit patterns and reinterpreted with `as_type`.
#include <metal_stdlib>
using namespace metal;

constant uint kThreads = 256;

// Source scales and biases are BF16; widen with a bit shift, never F16 rounding.
inline float bf16_value(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// Four 4-bit codes at `shift` as f32, built through half mantissas.
inline float4 q4_quad(uint w, uint shift) {
    const uint bits = w >> shift;
    const uint p0 = (bits & 0xFu) | ((bits & 0xF0u) << 12u);
    const uint p1 = ((bits >> 8u) & 0xFu) | (((bits >> 8u) & 0xF0u) << 12u);
    const half2 c0 = as_type<half2>(p0 | 0x64006400u) - half2(1024.0h);
    const half2 c1 = as_type<half2>(p1 | 0x64006400u) - half2(1024.0h);
    return float4(float2(c0), float2(c1));
}

// Sum of one simdgroup, reduced again across the threadgroup's groups.
inline float group_sum(float value, threadgroup float *shared, uint tid, uint lsize) {
    value = simd_sum(value);
    if ((tid & 31u) == 0u) {
        shared[tid >> 5] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint index = 0; index < lsize / 32u; ++index) {
        total += shared[index];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// One packed 4-bit block row against the half input, left unsummed.
inline float q4_block(device const uint4 *wrow,
                      device const ushort *srow,
                      device const ushort *brow,
                      device const float *x,
                      uint at,
                      uint words_per_group) {
    const uint4 block = wrow[at];
    const uint g = (at << 2) / words_per_group;
    const float scale = bf16_value(srow[g]);
    const float bias = bf16_value(brow[g]);
    const uint base = at << 5;
    // Four neighbours are one aligned float4, so a word costs two loads.
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float acc = 0.0f;
    #pragma unroll
    for (uint b = 0; b < 4; ++b) {
        const uint word = block[b];
        #pragma unroll
        for (uint j = 0; j < 8; j += 4) {
            const float4 wv = q4_quad(word, 4u * j) * scale + float4(bias);
            acc += dot(wv, x4[(base + (b << 3) + j) >> 2]);
        }
    }
    return acc;
}

// Every 4-bit block of one row against the half input, summed per lane.
inline float q4_span(device const uint4 *wrow,
                    device const ushort *srow,
                    device const ushort *brow,
                    device const float *x,
                    uint start,
                    uint stride,
                    uint nblocks,
                    uint words_per_group) {
    // Four independent blocks in flight per thread, enough to cover DRAM latency.
    float acc = 0.0f;
    uint i = start;
    const uint step = 4u * stride;
    for (; i + 3u * stride < nblocks; i += step) {
        #pragma unroll
        for (uint part = 0; part < 4u; ++part) {
            acc += q4_block(wrow, srow, brow, x, i + part * stride, words_per_group);
        }
    }
    for (; i < nblocks; i += stride) {
        acc += q4_block(wrow, srow, brow, x, i, words_per_group);
    }
    return acc;
}

// One row per simdgroup: lane 0..31 walk the row in 32 block steps.
inline float q4_row(device const uint4 *wrow,
                    device const ushort *srow,
                    device const ushort *brow,
                    device const float *x,
                    uint lane,
                    uint nblocks,
                    uint words_per_group) {
    return q4_span(wrow, srow, brow, x, lane, 32u, nblocks, words_per_group);
}

// Root-mean-square norm over `groups` blocks of `group` values, optional weight.
kernel void q4_rmsnorm(device float *x [[buffer(0)]],
                       device const float *w [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       device half *out_half [[buffer(3)]],
                       device const float *residual [[buffer(4)]],
                       device const float *inject [[buffer(6)]],
                       device const uint *p [[buffer(7)]],
                       uint tgid [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lsize [[threads_per_threadgroup]]) {
    threadgroup float shared[8];
    const uint group = p[0];
    const float eps = as_type<float>(p[1]);
    const uint has_weight = p[2];
    const uint write_half = p[3];
    const uint do_add = p[4];
    const uint quads = group >> 2;
    const uint rem = group & 3u;
    // One float4 per step, so the two dependent passes issue wide loads.
    device float4 *x4 = reinterpret_cast<device float4 *>(x + tgid * group);
    device const float4 *w4 = reinterpret_cast<device const float4 *>(w + tgid * group);
    device float4 *out4 = reinterpret_cast<device float4 *>(out + tgid * group);
    device half4 *half4_out = reinterpret_cast<device half4 *>(out_half + tgid * group);
    // Every copy reads the same branch output, only the scale differs.
    const float coef = do_add != 0u ? inject[tgid] : 0.0f;
    float4 acc = float4(0.0f);
    for (uint i = tid; i < quads; i += lsize) {
        float4 value = x4[i];
        if (do_add != 0u) {
            value += reinterpret_cast<device const float4 *>(residual)[i] * coef;
            x4[i] = value;
        }
        acc += value * value;
    }
    float sum = acc.x + acc.y + acc.z + acc.w;
    if (tid < rem) {
        const uint at = quads * 4u + tid;
        float value = x[tgid * group + at];
        if (do_add != 0u) {
            value += residual[at] * coef;
            x[tgid * group + at] = value;
        }
        sum += value * value;
    }
    const float scale = rsqrt(group_sum(sum, shared, tid, lsize) / float(group) + eps);
    for (uint i = tid; i < quads; i += lsize) {
        const float4 value = x4[i];
        const float4 weight = has_weight != 0u ? w4[i] : float4(1.0f);
        const float4 scaled = value * scale * weight;
        out4[i] = scaled;
        if (write_half != 0u) {
            half4_out[i] = half4(scaled);
        }
    }
    if (tid < rem) {
        const uint at = quads * 4u + tid;
        const float weight = has_weight != 0u ? w[tgid * group + at] : 1.0f;
        const float value = x[tgid * group + at] * scale * weight;
        out[tgid * group + at] = value;
        if (write_half != 0u) {
            out_half[tgid * group + at] = half(value);
        }
    }
}


// Hyper-connection down projection: the first rows feed the gate through silu,
// the last `hc` rows are the injection scales.
kernel void q4_hyper_down(device const uint *packed [[buffer(0)]],
                          device const ushort *scales [[buffer(1)]],
                          device const ushort *biases [[buffer(2)]],
                          device const float *x [[buffer(3)]],
                          device float *up [[buffer(4)]],
                          device float *inject [[buffer(5)]],
                          device const uint *p [[buffer(6)]],
                          uint tgid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint lowrank = p[3];
    const uint hc = p[4];
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint words_per_group = group >> 3;
    const uint nblocks = words >> 2;
    // Two rows ride one threadgroup as two independent halves, which halves the waves.
    const uint side = tid >> 7;
    const uint lane = tid & 127u;
    const uint row = tgid * 2u + side;
    threadgroup float shared[16];
    float acc = 0.0f;
    if (row < rows) {
        device const uint4 *wrow = reinterpret_cast<device const uint4 *>(packed + row * words);
        device const ushort *srow = scales + row * groups;
        device const ushort *brow = biases + row * groups;
        acc = q4_span(wrow, srow, brow, x, lane, 128u, nblocks, words_per_group);
    }
    const float sum = simd_sum(acc);
    if ((lane & 31u) == 0u) {
        shared[tid >> 5] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint at = 0u; at < 4u; ++at) {
        total += shared[(side << 2) + at];
    }
    if (lane == 0u && row < rows) {
        const float value = total * (1.0f / float(hc));
        if (row < lowrank) {
            up[row] = value / (1.0f + exp(-value));
        } else {
            inject[row - lowrank] = 2.0f / (1.0f + exp(-value));
        }
    }
}

// Mean over the hyper copies of `sigmoid(up) * normed`, in f32 and f16 form.
// Up projection and the hyper mix, one thread per row of the four copies.
kernel void q4_hyper_up_mix(device const uint *packed [[buffer(0)]],
                            device const ushort *scales [[buffer(1)]],
                            device const ushort *biases [[buffer(2)]],
                            device const float *x [[buffer(3)]],
                            device const float *normed [[buffer(4)]],
                            device float *out [[buffer(5)]],
                            device half *out_half [[buffer(6)]],
                            device const uint *p [[buffer(7)]],
                            uint tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint hidden = p[2];
    const uint hc = p[3];
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint words_per_group = group >> 3;
    const uint nblocks = words >> 2;
    // Four lanes share a row, so the 256-deep dot does not serialize one thread.
    const uint slot = tid >> 2;
    const uint part = tid & 3u;
    const uint copy = slot >> 5;
    const uint index = tgid * 32u + (slot & 31u);
    const uint valid = copy < hc && index < hidden;
    const uint row = valid ? copy * hidden + index : 0u;
    device const uint4 *wrow = reinterpret_cast<device const uint4 *>(packed + row * words);
    device const ushort *srow = scales + row * groups;
    device const ushort *brow = biases + row * groups;
    float acc = valid ? q4_span(wrow, srow, brow, x, part, 4u, nblocks, words_per_group) : 0.0f;
    // A group of four lanes holds one row, so two shuffles finish the sum.
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    threadgroup float sums[128];
    if (part == 0u) {
        sums[slot] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (copy == 0u && part == 0u && index < hidden) {
        float sum = 0.0f;
        for (uint at = 0u; at < hc; ++at) {
            sum += (1.0f / (1.0f + exp(-sums[(at << 5) + (slot & 31u)]))) * normed[at * hidden + index];
        }
        out[index] = sum / float(hc);
    }
}


// Branch output projection: the result also lands in every hyper copy, scaled by
// its own injection factor, so the residual needs no extra dispatch.
kernel void q4_gdn_conv_norm(device const float *qkv [[buffer(0)]],
                             device const float *weight [[buffer(1)]],
                             device float *state [[buffer(2)]],
                             device float *conv_out [[buffer(3)]],
                             device float *q2 [[buffer(4)]],
                             device float *k2 [[buffer(5)]],
                             device const uint *p [[buffer(7)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lsize [[threads_per_threadgroup]]) {
    threadgroup float shared[32];
    const uint channels = p[0];
    const uint taps = p[1];
    const uint history = p[2];
    const uint head_dim = p[3];
    const uint key_heads = p[4];
    // First the q heads, then the k heads, then the value heads.
    const uint part = tgid / key_heads;
    const uint head = tgid - part * key_heads;
    const uint base = part * key_heads * head_dim;
    const uint channel = base + head * head_dim + tid;
    float sum = weight[channel * taps + taps - 1] * qkv[channel];
    for (uint tap = 0; tap < taps - 1; ++tap) {
        sum += weight[channel * taps + tap] * state[tap * channels + channel];
    }
    const float value = sum / (1.0f + exp(-sum));
    conv_out[channel] = value;
    for (uint slot = 0; slot + 1 < history; ++slot) {
        state[slot * channels + channel] = state[(slot + 1) * channels + channel];
    }
    state[(history - 1) * channels + channel] = qkv[channel];
    // Q and K get an l2 norm over their own head row, V is done here.
    if (part < 2u) {
        const float scale = as_type<float>(p[6 + part]);
        const float norm = scale * (rsqrt(group_sum(value * value, shared, tid, lsize) + 1e-6f));
        if (part == 0u) {
            q2[head * head_dim + tid] = value * norm;
        } else {
            k2[head * head_dim + tid] = value * norm;
        }
    }
}

// One gated delta rule step per value head, one thread per value lane.
kernel void q4_gdn_delta(device const float *q [[buffer(0)]],
                         device const float *k [[buffer(1)]],
                         device const float *v [[buffer(2)]],
                         device const float *a [[buffer(3)]],
                         device const float *b [[buffer(4)]],
                         device const float *a_log [[buffer(5)]],
                         device const float *dt_bias [[buffer(6)]],
                         device float *state [[buffer(7)]],
                         device float *out [[buffer(8)]],
                         device const uint *p [[buffer(9)]],
                         uint head [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    const uint value_dim = p[1];
    const uint group = p[2];
    // Qwen4 state is 128 keys by 128 values, so four parts own 32 rows each.
    const uint lane = tid % value_dim;
    const uint part = tid / value_dim;
    const uint begin = part * 32u;
    const float beta = 1.0f / (1.0f + exp(-b[head]));
    const float sp = a[head] + dt_bias[head];
    const float softplus = sp > 20.0f ? sp : log(1.0f + exp(sp));
    const float decay = exp(-exp(a_log[head]) * softplus);
    const uint key_head = head / group;
    device const float *qp = q + key_head * value_dim;
    device const float *kp = k + key_head * value_dim;
    device float *matrix = state + head * 128u * value_dim;
    // Decayed rows stay in registers, so the state is read once and written once.
    float rows[32];
    float kv_mem = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        const float value = matrix[(begin + i) * value_dim + lane] * decay;
        rows[i] = value;
        kv_mem += value * kp[begin + i];
    }
    threadgroup float partial[1024];
    threadgroup float summed[1024];
    partial[tid] = kv_mem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Every part sums the same four values in the same order, so delta is shared.
    float total = partial[lane];
    for (uint at = 1u; at < 4u; ++at) {
        total += partial[at * value_dim + lane];
    }
    const float delta = (v[head * value_dim + lane] - total) * beta;
    float result = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        const uint at = (begin + i) * value_dim + lane;
        const float value = rows[i] + kp[begin + i] * delta;
        matrix[at] = value;
        result += value * qp[begin + i];
    }
    summed[tid] = result;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Part zero owns the output row and folds the four partial dot products.
    if (part == 0u) {
        float acc = summed[lane];
        for (uint at = 1u; at < 4u; ++at) {
            acc += summed[at * value_dim + lane];
        }
        out[head * value_dim + lane] = acc;
    }
}

// Chunked conv pass: the state stays put, so every token reads the same history.
kernel void q4_gdn_conv_scan(device const float *qkv [[buffer(0)]],
                             device const float *weight [[buffer(1)]],
                             device const float *state [[buffer(2)]],
                             device float *conv_out [[buffer(3)]],
                             device float *q2 [[buffer(4)]],
                             device float *k2 [[buffer(5)]],
                             device const uint *p [[buffer(7)]],
                             device const uint *count [[buffer(8)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lsize [[threads_per_threadgroup]]) {
    threadgroup float shared[32];
    const uint channels = p[0];
    const uint taps = p[1];
    const uint history = p[2];
    const uint head_dim = p[3];
    const uint key_heads = p[4];
    const uint value_heads = p[5];
    const uint tokens = count[0];
    const uint groups = key_heads * 2u + value_heads;
    const uint token = tgid / groups;
    if (token >= tokens) {
        return;
    }
    const uint at = tgid - token * groups;
    const uint part = at / key_heads;
    const uint head = at - part * key_heads;
    const uint channel = part * key_heads * head_dim + head * head_dim + tid;
    const uint row = token * channels + channel;
    float sum = weight[channel * taps + taps - 1] * qkv[row];
    for (uint tap = 0; tap + 1 < taps; ++tap) {
        const int source = int(token) + int(tap) - int(history);
        // Negative positions fall back to the state the chunk started with.
        const float value = source >= 0
            ? qkv[uint(source) * channels + channel]
            : state[(uint(source) + history) * channels + channel];
        sum += weight[channel * taps + tap] * value;
    }
    const float value = sum / (1.0f + exp(-sum));
    conv_out[row] = value;
    // Q and K get an l2 norm over their own head row, V is done here.
    if (part < 2u) {
        const float scale = as_type<float>(p[7 + part]);
        const float norm = scale * (rsqrt(group_sum(value * value, shared, tid, lsize) + 1e-6f));
        const uint target = token * key_heads * head_dim + head * head_dim + tid;
        if (part == 0u) {
            q2[target] = value * norm;
        } else {
            k2[target] = value * norm;
        }
    }
}

// Moves the conv history forward by a whole chunk, oldest write first.
kernel void q4_gdn_conv_advance(device const float *qkv [[buffer(0)]],
                                device float *state [[buffer(1)]],
                                device const uint *p [[buffer(2)]],
                                device const uint *count [[buffer(3)]],
                                uint tid [[thread_position_in_grid]]) {
    const uint channels = p[0];
    const uint history = p[1];
    const uint tokens = count[0];
    if (tid >= channels) {
        return;
    }
    for (uint slot = 0; slot < history; ++slot) {
        const int source = int(tokens) + int(slot) - int(history);
        // Anything before the chunk still lives in the old state.
        state[slot * channels + tid] = source >= 0
            ? qkv[uint(source) * channels + tid]
            : state[(uint(source) + history) * channels + tid];
    }
}

// One delta-rule pass over a chunk, tokens strictly in order.
kernel void q4_gdn_scan(device const float *q [[buffer(0)]],
                        device const float *k [[buffer(1)]],
                        device const float *v [[buffer(2)]],
                        device const float *a [[buffer(3)]],
                        device const float *b [[buffer(4)]],
                        device const float *a_log [[buffer(5)]],
                        device const float *dt_bias [[buffer(6)]],
                        device float *state [[buffer(7)]],
                        device float *out [[buffer(8)]],
                        device const uint *p [[buffer(9)]],
                        device const uint *count [[buffer(10)]],
                        uint head [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    // Key rows are stored q then k per token, so this is the width of one half.
    const uint key_row = p[0];
    const uint value_dim = p[1];
    const uint group = p[2];
    const uint tokens = count[0];
    const uint conv_dim = p[4];
    const uint value_heads = p[5];
    // Padded batch buffers may space the a/b rows wider than the head count.
    const uint beta_stride = p[6];
    const uint lane = tid % value_dim;
    const uint part = tid / value_dim;
    const uint begin = part * 32u;
    threadgroup float partial[1024];
    threadgroup float summed[1024];
    const uint key_head = head / group;
    device float *matrix = state + head * 128u * value_dim;
    for (uint token = 0; token < tokens; ++token) {
        const float beta = 1.0f / (1.0f + exp(-b[token * beta_stride + head]));
        const float sp = a[token * beta_stride + head] + dt_bias[head];
        const float softplus = sp > 20.0f ? sp : log(1.0f + exp(sp));
        const float decay = exp(-exp(a_log[head]) * softplus);
        device const float *qp = q + token * key_row + key_head * value_dim;
        device const float *kp = k + token * key_row + key_head * value_dim;
        // V starts right after the q and k halves of the same token.
        device const float *vp = v + token * conv_dim + 2u * key_row + head * value_dim;
        // Decayed rows stay in registers, so the state is read once and written once.
        float rows[32];
        float kv_mem = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            const float value = matrix[(begin + i) * value_dim + lane] * decay;
            rows[i] = value;
            kv_mem += value * kp[begin + i];
        }
        partial[tid] = kv_mem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = partial[lane];
        for (uint at = 1u; at < 4u; ++at) {
            total += partial[at * value_dim + lane];
        }
        const float delta = (vp[lane] - total) * beta;
        float result = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            const uint at = (begin + i) * value_dim + lane;
            const float value = rows[i] + kp[begin + i] * delta;
            matrix[at] = value;
            result += value * qp[begin + i];
        }
        summed[tid] = result;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Part zero owns the output row and folds the four partial dot products.
        if (part == 0u) {
            float acc = summed[lane];
            for (uint at = 1u; at < 4u; ++at) {
                acc += summed[at * value_dim + lane];
            }
            out[token * value_heads * value_dim + head * value_dim + lane] = acc;
        }
        // The next token rewrites the partials, so let part zero finish first.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Precomputes the per-token decay and beta denominator for the scan.
kernel void gdn_prep_rows(device const float *a [[buffer(0)]],
                          device const float *b [[buffer(1)]],
                          device const float *a_log [[buffer(2)]],
                          device const float *dt_bias [[buffer(3)]],
                          device float *decay [[buffer(4)]],
                          device float *den [[buffer(5)]],
                          device const uint *count [[buffer(6)]],
                          constant uint *p [[buffer(7)]],
                          uint gid [[thread_position_in_grid]]) {
    const uint rows = count[0];
    const uint stride = p[0];
    const uint heads = p[1];
    const uint idx = gid;
    if (idx >= rows * heads) {
        return;
    }
    const uint token = idx / heads;
    const uint head = idx - token * heads;
    const uint at = token * stride + head;
    const float sp = a[at] + dt_bias[head];
    const float softplus = sp > 20.0f ? sp : log(1.0f + exp(sp));
    decay[at] = exp(-exp(a_log[head]) * softplus);
    den[at] = 1.0f + exp(-b[at]);
}

// Same delta rule, but the state rows stay in registers for the whole chunk.
// Chunked GDN scan: four lanes per value column hold the key-row quarters in
// registers, so the per-token reduction is a 4-lane shuffle with no barriers.
kernel void q4_gdn_scan_chunk(device const float *q [[buffer(0)]],
                              device const float *k [[buffer(1)]],
                              device const float *v [[buffer(2)]],
                              device const float *den_in [[buffer(4)]],
                              device const float *decay_in [[buffer(5)]],
                              device float *state [[buffer(7)]],
                              device float *out [[buffer(8)]],
                              device const uint *p [[buffer(9)]],
                              device const uint *count [[buffer(10)]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint key_row = p[0];
    const uint value_dim = p[1];
    const uint group = p[2];
    const uint tokens = count[0];
    const uint conv_dim = p[4];
    const uint value_heads = p[5];
    const uint beta_stride = p[6];
    const uint chunk = p[7];
    const uint chunks = value_dim / chunk;
    const uint head = tgid / chunks;
    const uint chunk_idx = tgid - head * chunks;
    const uint local = tid % chunk;
    const uint part = tid / chunk;
    const uint lane = chunk_idx * chunk + local;
    const uint begin = part * 32u;
    threadgroup float partial[1024];
    threadgroup float summed[1024];
    const uint key_head = head / group;
    device float *matrix = state + head * 128u * value_dim;
    float rows[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        rows[i] = matrix[(begin + i) * value_dim + lane];
    }
    const uint slot = part * chunk + local;
    const uint out_stride = value_heads * value_dim;
    for (uint token = 0u; token < tokens; ++token) {
        const uint buf = token & 1u;
        const float den = den_in[token * beta_stride + head];
        const float decay = decay_in[token * beta_stride + head];
        device const float *qp = q + token * key_row + key_head * value_dim;
        device const float *kp = k + token * key_row + key_head * value_dim;
        device const float *vp = v + token * conv_dim + 2u * key_row + head * value_dim;
        const uint wlane = tid & 31u;
        const float kreg = kp[begin + wlane];
        const float qreg = qp[begin + wlane];
        float kv_mem = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            const float ki = simd_shuffle(kreg, ushort(i));
            rows[i] *= decay;
            kv_mem += rows[i] * ki;
        }
        partial[buf * 512u + slot] = kv_mem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The previous token's four partial outputs are ready after this barrier.
        if (part == 0u && token > 0u) {
            const uint prev = token - 1u;
            const uint prev_buf = prev & 1u;
            float acc = summed[prev_buf * 512u + local];
            for (uint at = 1u; at < 4u; ++at) {
                acc += summed[prev_buf * 512u + at * chunk + local];
            }
            out[prev * out_stride + head * value_dim + lane] = acc;
        }
        const uint pbase = buf * 512u + local;
        float total = partial[pbase];
        for (uint at = 1u; at < 4u; ++at) {
            total += partial[pbase + at * chunk];
        }
        const float delta = (vp[lane] - total) / den;
        float result = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            const float ki = simd_shuffle(kreg, ushort(i));
            const float qi = simd_shuffle(qreg, ushort(i));
            rows[i] += ki * delta;
            result += rows[i] * qi;
        }
        summed[buf * 512u + slot] = result;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0u && tokens > 0u) {
        const uint prev = tokens - 1u;
        const uint prev_buf = prev & 1u;
        float acc = summed[prev_buf * 512u + local];
        for (uint at = 1u; at < 4u; ++at) {
            acc += summed[prev_buf * 512u + at * chunk + local];
        }
        out[prev * out_stride + head * value_dim + lane] = acc;
    }
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        matrix[(begin + i) * value_dim + lane] = rows[i];
    }
}

// Wide split scan: 8 warps of 16 key rows over 32 value columns a threadgroup.
kernel void q4_gdn_scan_chunk_p8w(device const float *q [[buffer(0)]],
                                  device const float *k [[buffer(1)]],
                                  device const float *v [[buffer(2)]],
                                  device const float *den_in [[buffer(4)]],
                                  device const float *decay_in [[buffer(5)]],
                                  device float *state [[buffer(7)]],
                                  device float *out [[buffer(8)]],
                                  device const uint *p [[buffer(9)]],
                                  device const uint *count [[buffer(10)]],
                                  uint tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const uint key_row = p[0];
    const uint value_dim = p[1];
    const uint group = p[2];
    const uint tokens = count[0];
    const uint conv_dim = p[4];
    const uint value_heads = p[5];
    const uint beta_stride = p[6];
    const uint chunk = 32u;
    const uint chunks = value_dim / chunk;
    const uint head = tgid / chunks;
    const uint chunk_idx = tgid - head * chunks;
    const uint local = tid & 31u;
    const uint part = tid >> 5u;
    const uint lane = chunk_idx * chunk + local;
    const uint begin = part * 16u;
    threadgroup float partial[1024];
    threadgroup float summed[1024];
    const uint key_head = head / group;
    device float *matrix = state + head * 128u * value_dim;
    float rows[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        rows[i] = matrix[(begin + i) * value_dim + lane];
    }
    const uint slot = part * chunk + local;
    const uint out_stride = value_heads * value_dim;
    for (uint token = 0u; token < tokens; ++token) {
        const uint buf = token & 1u;
        const float den = den_in[token * beta_stride + head];
        const float decay = decay_in[token * beta_stride + head];
        device const float *qp = q + token * key_row + key_head * value_dim;
        device const float *kp = k + token * key_row + key_head * value_dim;
        device const float *vp = v + token * conv_dim + 2u * key_row + head * value_dim;
        const float kreg = kp[begin + local];
        const float qreg = qp[begin + local];
        float kv_mem = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const float ki = simd_shuffle(kreg, ushort(i));
            rows[i] *= decay;
            kv_mem += rows[i] * ki;
        }
        partial[buf * 512u + slot] = kv_mem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0u && token > 0u) {
            const uint prev = token - 1u;
            const uint prev_buf = prev & 1u;
            float acc = summed[prev_buf * 512u + local];
            #pragma unroll
            for (uint at = 1u; at < 8u; ++at) {
                acc += summed[prev_buf * 512u + at * chunk + local];
            }
            out[prev * out_stride + head * value_dim + lane] = acc;
        }
        const uint pbase = buf * 512u + local;
        float total = partial[pbase];
        #pragma unroll
        for (uint at = 1u; at < 8u; ++at) {
            total += partial[pbase + at * chunk];
        }
        const float delta = (vp[lane] - total) / den;
        float result = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const float ki = simd_shuffle(kreg, ushort(i));
            const float qi = simd_shuffle(qreg, ushort(i));
            rows[i] += ki * delta;
            result += rows[i] * qi;
        }
        summed[buf * 512u + slot] = result;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0u && tokens > 0u) {
        const uint prev = tokens - 1u;
        const uint prev_buf = prev & 1u;
        float acc = summed[prev_buf * 512u + local];
        #pragma unroll
        for (uint at = 1u; at < 8u; ++at) {
            acc += summed[prev_buf * 512u + at * chunk + local];
        }
        out[prev * out_stride + head * value_dim + lane] = acc;
    }
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        matrix[(begin + i) * value_dim + lane] = rows[i];
    }
}

// Lane-split scan: eight lanes hold the key columns of two state rows.
kernel void q4_gdn_scan_lane(device const float *q [[buffer(0)]],
                             device const float *k [[buffer(1)]],
                             device const float *v [[buffer(2)]],
                             device const float *den_in [[buffer(4)]],
                             device const float *decay_in [[buffer(5)]],
                             device float *state [[buffer(7)]],
                             device float *out [[buffer(8)]],
                             device const uint *p [[buffer(9)]],
                             device const uint *count [[buffer(10)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint key_row = p[0];
    const uint value_dim = p[1];
    const uint group = p[2];
    const uint tokens = count[0];
    const uint conv_dim = p[4];
    const uint value_heads = p[5];
    const uint beta_stride = p[6];
    const uint rows_tg = 32u;
    const uint groups_per_head = value_dim / rows_tg;
    const uint value_head = tgid / groups_per_head;
    const uint row_base = (tgid - value_head * groups_per_head) * rows_tg;
    const uint key_head = value_head / group;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row0 = (sg * 2u) * 4u + (lane >> 3u);
    const uint row1 = row0 + 4u;
    const uint column = (lane & 7u) * 16u;
    device float *matrix = state + value_head * 128u * value_dim;
    float4 st0[4];
    float4 st1[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        float4 a;
        float4 b;
        const uint key0 = column + c * 4u;
        a.x = matrix[(key0 + 0u) * value_dim + row_base + row0];
        a.y = matrix[(key0 + 1u) * value_dim + row_base + row0];
        a.z = matrix[(key0 + 2u) * value_dim + row_base + row0];
        a.w = matrix[(key0 + 3u) * value_dim + row_base + row0];
        b.x = matrix[(key0 + 0u) * value_dim + row_base + row1];
        b.y = matrix[(key0 + 1u) * value_dim + row_base + row1];
        b.z = matrix[(key0 + 2u) * value_dim + row_base + row1];
        b.w = matrix[(key0 + 3u) * value_dim + row_base + row1];
        st0[c] = a;
        st1[c] = b;
    }
    threadgroup float keys_s[8u * 128u];
    threadgroup float queries_s[8u * 128u];
    threadgroup float values_s[8u * 32u];
    threadgroup float outputs_s[8u * 32u];
    threadgroup float gates_s[16u];
    auto stage_tokens = [&](uint start) {
        #pragma unroll
        for (uint n = 0u; n < 2u; ++n) {
            const uint flat = (n * 128u + tid) * 4u;
            const uint token = flat >> 7u;
            const uint col = flat & 127u;
            if (start + token < tokens) {
                const ulong at = ulong(start + token) * key_row + ulong(key_head) * value_dim + col;
                *reinterpret_cast<threadgroup float4 *>(keys_s + token * 128u + col) =
                    *reinterpret_cast<device const float4 *>(k + at);
                *reinterpret_cast<threadgroup float4 *>(queries_s + token * 128u + col) =
                    *reinterpret_cast<device const float4 *>(q + at);
            }
        }
        if (tid < 64u) {
            const uint flat = tid * 4u;
            const uint token = flat >> 5u;
            const uint idx = flat & 31u;
            if (start + token < tokens) {
                const ulong at = ulong(start + token) * conv_dim + 2ul * key_row +
                                 ulong(value_head) * value_dim + row_base + idx;
                *reinterpret_cast<threadgroup float4 *>(values_s + token * 32u + idx) =
                    *reinterpret_cast<device const float4 *>(v + at);
            }
        }
        if (tid < 8u) {
            float dec = 0.0f;
            float den = 0.0f;
            if (start + tid < tokens) {
                const uint at = (start + tid) * beta_stride + value_head;
                dec = decay_in[at];
                den = den_in[at];
            }
            gates_s[tid] = dec;
            gates_s[8u + tid] = den;
        }
    };
    stage_tokens(0u);
    for (uint start = 0u; start < tokens; start += 8u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint live = min(8u, tokens - start);
        for (uint t = 0u; t < live; ++t) {
            const float d = gates_s[t];
            const float den = gates_s[8u + t];
            float4 kv[4];
            float4 qv[4];
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                kv[c] = *reinterpret_cast<threadgroup const float4 *>(
                    keys_s + t * 128u + column + c * 4u);
                qv[c] = *reinterpret_cast<threadgroup const float4 *>(
                    queries_s + t * 128u + column + c * 4u);
            }
            float4 p0 = float4(0.0f);
            float4 p1 = float4(0.0f);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                st0[c] *= d;
                p0 = fma(st0[c], kv[c], p0);
                st1[c] *= d;
                p1 = fma(st1[c], kv[c], p1);
            }
            float m0 = (p0.x + p0.y) + (p0.z + p0.w);
            float m1 = (p1.x + p1.y) + (p1.z + p1.w);
            m0 += simd_shuffle_xor(m0, 1u);
            m0 += simd_shuffle_xor(m0, 2u);
            m0 += simd_shuffle_xor(m0, 4u);
            m1 += simd_shuffle_xor(m1, 1u);
            m1 += simd_shuffle_xor(m1, 2u);
            m1 += simd_shuffle_xor(m1, 4u);
            const float v0 = values_s[t * 32u + row0];
            const float v1 = values_s[t * 32u + row1];
            const float d0 = (v0 - m0) / den;
            const float d1 = (v1 - m1) / den;
            p0 = float4(0.0f);
            p1 = float4(0.0f);
            const float4 dv0 = float4(d0);
            const float4 dv1 = float4(d1);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                st0[c] = fma(kv[c], dv0, st0[c]);
                p0 = fma(st0[c], qv[c], p0);
                st1[c] = fma(kv[c], dv1, st1[c]);
                p1 = fma(st1[c], qv[c], p1);
            }
            float r0 = (p0.x + p0.y) + (p0.z + p0.w);
            float r1 = (p1.x + p1.y) + (p1.z + p1.w);
            r0 += simd_shuffle_xor(r0, 1u);
            r0 += simd_shuffle_xor(r0, 2u);
            r0 += simd_shuffle_xor(r0, 4u);
            r1 += simd_shuffle_xor(r1, 1u);
            r1 += simd_shuffle_xor(r1, 2u);
            r1 += simd_shuffle_xor(r1, 4u);
            if ((lane & 7u) == 0u) {
                outputs_s[t * 32u + row0] = r0;
                outputs_s[t * 32u + row1] = r1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint flat = tid * 4u;
            const uint token = flat >> 5u;
            const uint idx = flat & 31u;
            if (start + token < tokens) {
                const ulong at = ulong(start + token) * (value_heads * value_dim) +
                                 ulong(value_head) * value_dim + row_base + idx;
                *reinterpret_cast<device float4 *>(out + at) =
                    *reinterpret_cast<threadgroup const float4 *>(outputs_s + token * 32u + idx);
            }
        }
        if (start + 8u < tokens) {
            stage_tokens(start + 8u);
        }
    }
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint key0 = column + c * 4u;
        matrix[(key0 + 0u) * value_dim + row_base + row0] = st0[c].x;
        matrix[(key0 + 1u) * value_dim + row_base + row0] = st0[c].y;
        matrix[(key0 + 2u) * value_dim + row_base + row0] = st0[c].z;
        matrix[(key0 + 3u) * value_dim + row_base + row0] = st0[c].w;
        matrix[(key0 + 0u) * value_dim + row_base + row1] = st1[c].x;
        matrix[(key0 + 1u) * value_dim + row_base + row1] = st1[c].y;
        matrix[(key0 + 2u) * value_dim + row_base + row1] = st1[c].z;
        matrix[(key0 + 3u) * value_dim + row_base + row1] = st1[c].w;
    }
}

// Split scan: 8 key parts of 16 rows over 16 value columns a threadgroup.
kernel void q4_gdn_scan_chunk_p8(device const float *q [[buffer(0)]],
                                 device const float *k [[buffer(1)]],
                                 device const float *v [[buffer(2)]],
                                 device const float *den_in [[buffer(4)]],
                                 device const float *decay_in [[buffer(5)]],
                                 device float *state [[buffer(7)]],
                                 device float *out [[buffer(8)]],
                                 device const uint *p [[buffer(9)]],
                                 device const uint *count [[buffer(10)]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint key_row = p[0];
    const uint value_dim = p[1];
    const uint group = p[2];
    const uint tokens = count[0];
    const uint conv_dim = p[4];
    const uint value_heads = p[5];
    const uint beta_stride = p[6];
    const uint chunk = 16u;
    const uint chunks = value_dim / chunk;
    const uint head = tgid / chunks;
    const uint chunk_idx = tgid - head * chunks;
    const uint local = tid & 15u;
    const uint part = tid >> 4u;
    const uint lane = chunk_idx * chunk + local;
    const uint begin = part * 16u;
    const uint shuf_base = (tid & 31u) & 16u;
    threadgroup float partial[1024];
    threadgroup float summed[1024];
    const uint key_head = head / group;
    device float *matrix = state + head * 128u * value_dim;
    float rows[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        rows[i] = matrix[(begin + i) * value_dim + lane];
    }
    const uint slot = part * chunk + local;
    const uint out_stride = value_heads * value_dim;
    for (uint token = 0u; token < tokens; ++token) {
        const uint buf = token & 1u;
        const float den = den_in[token * beta_stride + head];
        const float decay = decay_in[token * beta_stride + head];
        device const float *qp = q + token * key_row + key_head * value_dim;
        device const float *kp = k + token * key_row + key_head * value_dim;
        device const float *vp = v + token * conv_dim + 2u * key_row + head * value_dim;
        const uint wlane = tid & 15u;
        const float kreg = kp[begin + wlane];
        const float qreg = qp[begin + wlane];
        float kv_mem = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const float ki = simd_shuffle(kreg, ushort(shuf_base + i));
            rows[i] *= decay;
            kv_mem += rows[i] * ki;
        }
        partial[buf * 512u + slot] = kv_mem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0u && token > 0u) {
            const uint prev = token - 1u;
            const uint prev_buf = prev & 1u;
            float acc = summed[prev_buf * 512u + local];
            #pragma unroll
            for (uint at = 1u; at < 8u; ++at) {
                acc += summed[prev_buf * 512u + at * chunk + local];
            }
            out[prev * out_stride + head * value_dim + lane] = acc;
        }
        const uint pbase = buf * 512u + local;
        float total = partial[pbase];
        #pragma unroll
        for (uint at = 1u; at < 8u; ++at) {
            total += partial[pbase + at * chunk];
        }
        const float delta = (vp[lane] - total) / den;
        float result = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const float ki = simd_shuffle(kreg, ushort(shuf_base + i));
            const float qi = simd_shuffle(qreg, ushort(shuf_base + i));
            rows[i] += ki * delta;
            result += rows[i] * qi;
        }
        summed[buf * 512u + slot] = result;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0u && tokens > 0u) {
        const uint prev = tokens - 1u;
        const uint prev_buf = prev & 1u;
        float acc = summed[prev_buf * 512u + local];
        #pragma unroll
        for (uint at = 1u; at < 8u; ++at) {
            acc += summed[prev_buf * 512u + at * chunk + local];
        }
        out[prev * out_stride + head * value_dim + lane] = acc;
    }
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        matrix[(begin + i) * value_dim + lane] = rows[i];
    }
}

// Transposed scan: each lane holds 16 key columns of one value row.
kernel void q4_gdn_scan_chunk2(device const float *q [[buffer(0)]],
                               device const float *k [[buffer(1)]],
                               device const float *v [[buffer(2)]],
                               device const float *den_in [[buffer(4)]],
                               device const float *decay_in [[buffer(5)]],
                               device float *state [[buffer(7)]],
                               device float *out [[buffer(8)]],
                               device const uint *p [[buffer(9)]],
                               device const uint *count [[buffer(10)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint key_row = p[0];
    const uint value_dim = p[1];
    const uint group = p[2];
    const uint tokens = count[0];
    const uint conv_dim = p[4];
    const uint value_heads = p[5];
    const uint beta_stride = p[6];
    constexpr uint Rows = 16u;
    constexpr uint Columns = 16u;
    const uint groups_per_head = value_dim / Rows;
    const uint head = tgid / groups_per_head;
    const uint row_group = tgid - head * groups_per_head;
    const uint sgid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row_in_tg = sgid * 4u + lane / 8u;
    const uint value_row = row_group * Rows + row_in_tg;
    const uint col_group = lane & 7u;
    const uint key_col = col_group * Columns;
    const uint key_head = head / group;
    device float *matrix = state + head * 128u * value_dim;
    float state_v[Columns];
    #pragma unroll
    for (uint i = 0u; i < Columns; ++i) {
        state_v[i] = matrix[(key_col + i) * value_dim + value_row];
    }
    const uint out_stride = value_heads * value_dim;
    for (uint token = 0u; token < tokens; ++token) {
        const float den = den_in[token * beta_stride + head];
        const float decay = decay_in[token * beta_stride + head];
        device const float *qp = q + token * key_row + key_head * value_dim;
        device const float *kp = k + token * key_row + key_head * value_dim;
        device const float4 *q4 = reinterpret_cast<device const float4 *>(qp + key_col);
        device const float4 *k4 = reinterpret_cast<device const float4 *>(kp + key_col);
        float4 kf[4];
        float4 qf[4];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            kf[c] = k4[c];
            qf[c] = q4[c];
        }
        const float vv = v[token * conv_dim + 2u * key_row + head * value_dim + value_row];
        float4 partial = float4(0.0f);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float4 st = float4(state_v[c * 4u], state_v[c * 4u + 1u],
                               state_v[c * 4u + 2u], state_v[c * 4u + 3u]);
            st *= decay;
            partial = fma(st, kf[c], partial);
            state_v[c * 4u] = st.x;
            state_v[c * 4u + 1u] = st.y;
            state_v[c * 4u + 2u] = st.z;
            state_v[c * 4u + 3u] = st.w;
        }
        float memory = (partial.x + partial.y) + (partial.z + partial.w);
        memory += simd_shuffle_xor(memory, 1u);
        memory += simd_shuffle_xor(memory, 2u);
        memory += simd_shuffle_xor(memory, 4u);
        const float delta = (vv - memory) / den;
        partial = float4(0.0f);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float4 st = float4(state_v[c * 4u], state_v[c * 4u + 1u],
                               state_v[c * 4u + 2u], state_v[c * 4u + 3u]);
            st = fma(kf[c], float4(delta), st);
            partial = fma(st, qf[c], partial);
            state_v[c * 4u] = st.x;
            state_v[c * 4u + 1u] = st.y;
            state_v[c * 4u + 2u] = st.z;
            state_v[c * 4u + 3u] = st.w;
        }
        float result = (partial.x + partial.y) + (partial.z + partial.w);
        result += simd_shuffle_xor(result, 1u);
        result += simd_shuffle_xor(result, 2u);
        result += simd_shuffle_xor(result, 4u);
        if (col_group == 0u) {
            out[token * out_stride + head * value_dim + value_row] = result;
        }
    }
    #pragma unroll
    for (uint i = 0u; i < Columns; ++i) {
        matrix[(key_col + i) * value_dim + value_row] = state_v[i];
    }
}

// Transposed scan with an eight-token shared stage for q, k and v.
kernel void q4_gdn_scan_chunk3(device const float *q [[buffer(0)]],
                               device const float *k [[buffer(1)]],
                               device const float *v [[buffer(2)]],
                               device const float *den_in [[buffer(4)]],
                               device const float *decay_in [[buffer(5)]],
                               device float *state [[buffer(7)]],
                               device float *out [[buffer(8)]],
                               device const uint *p [[buffer(9)]],
                               device const uint *count [[buffer(10)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint key_row = p[0];
    const uint value_dim = p[1];
    const uint group = p[2];
    const uint tokens = count[0];
    const uint conv_dim = p[4];
    const uint value_heads = p[5];
    const uint beta_stride = p[6];
    constexpr uint Rows = 16u;
    constexpr uint Columns = 16u;
    constexpr uint Block = 4u;
    threadgroup float keys[Block * 128u];
    threadgroup float queries[Block * 128u];
    threadgroup float values[Block * Rows];
    threadgroup float gates[Block * 2u];
    const uint groups_per_head = value_dim / Rows;
    const uint head = tgid / groups_per_head;
    const uint row_group = tgid - head * groups_per_head;
    const uint sgid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row_in_tg = sgid * 4u + lane / 8u;
    const uint value_row = row_group * Rows + row_in_tg;
    const uint col_group = lane & 7u;
    const uint key_col = col_group * Columns;
    const uint key_head = head / group;
    const uint row_base = row_group * Rows;
    const uint out_stride = value_heads * value_dim;
    device float *matrix = state + head * 128u * value_dim;
    float4 s4[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        s4[c] = float4(
            matrix[(key_col + c * 4u) * value_dim + value_row],
            matrix[(key_col + c * 4u + 1u) * value_dim + value_row],
            matrix[(key_col + c * 4u + 2u) * value_dim + value_row],
            matrix[(key_col + c * 4u + 3u) * value_dim + value_row]);
    }
    auto stage = [&](uint start) {
        // One float4 chunk per thread covers the block's four 128-wide rows.
        {
            const uint chunk = tid;
            const uint token = chunk >> 5u;
            const uint col = (chunk & 31u) * 4u;
            const uint at = start + token;
            float4 qv = float4(0.0f);
            float4 kv = float4(0.0f);
            if (at < tokens) {
                const ulong row_at = ulong(at) * key_row + key_head * value_dim + col;
                qv = *reinterpret_cast<device const float4 *>(q + row_at);
                kv = *reinterpret_cast<device const float4 *>(k + row_at);
            }
            *reinterpret_cast<threadgroup float4 *>(queries + token * 128u + col) = qv;
            *reinterpret_cast<threadgroup float4 *>(keys + token * 128u + col) = kv;
        }
        if (tid < Block * Rows) {
            const uint vtoken = tid >> 4u;
            const uint vrow = tid & 15u;
            float vv = 0.0f;
            if (start + vtoken < tokens) {
                vv = v[ulong(start + vtoken) * conv_dim + 2u * key_row +
                        head * value_dim + row_base + vrow];
            }
            values[tid] = vv;
        }
        if (tid < Block) {
            const uint at = start + tid;
            float d = 0.0f;
            float inv = 0.0f;
            if (at < tokens) {
                const ulong gate_at = ulong(at) * beta_stride + head;
                d = decay_in[gate_at];
                inv = 1.0f / den_in[gate_at];
            }
            gates[tid] = d;
            gates[Block + tid] = inv;
        }
    };
    for (uint start = 0u; start < tokens; start += Block) {
        stage(start);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint count = min(Block, tokens - start);
        for (uint t = 0u; t < count; ++t) {
            const float d = gates[t];
            const float inv = gates[Block + t];
            const threadgroup float4 *k4 = reinterpret_cast<const threadgroup float4 *>(
                keys + t * 128u + key_col);
            const threadgroup float4 *q4 = reinterpret_cast<const threadgroup float4 *>(
                queries + t * 128u + key_col);
            float4 kf[4];
            float4 qf[4];
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                kf[c] = k4[c];
                qf[c] = q4[c];
            }
            const float vv = values[t * Rows + row_in_tg];
            float4 partial = float4(0.0f);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                s4[c] *= d;
                partial = fma(s4[c], kf[c], partial);
            }
            float memory = (partial.x + partial.y) + (partial.z + partial.w);
            memory += simd_shuffle_xor(memory, 1u);
            memory += simd_shuffle_xor(memory, 2u);
            memory += simd_shuffle_xor(memory, 4u);
            const float delta = (vv - memory) * inv;
            partial = float4(0.0f);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                s4[c] = fma(kf[c], float4(delta), s4[c]);
                partial = fma(s4[c], qf[c], partial);
            }
            float result = (partial.x + partial.y) + (partial.z + partial.w);
            result += simd_shuffle_xor(result, 1u);
            result += simd_shuffle_xor(result, 2u);
            result += simd_shuffle_xor(result, 4u);
            if (col_group == 0u) {
                out[ulong(start + t) * out_stride + head * value_dim + value_row] = result;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        matrix[(key_col + c * 4u) * value_dim + value_row] = s4[c].x;
        matrix[(key_col + c * 4u + 1u) * value_dim + value_row] = s4[c].y;
        matrix[(key_col + c * 4u + 2u) * value_dim + value_row] = s4[c].z;
        matrix[(key_col + c * 4u + 3u) * value_dim + value_row] = s4[c].w;
    }
}

// Transposed chunk scan with a shared float stage and vector state rows.
kernel void q4_gdn_scan_chunk4(device const float *q [[buffer(0)]],
                               device const float *k [[buffer(1)]],
                               device const float *v [[buffer(2)]],
                               device const float *den_in [[buffer(4)]],
                               device const float *decay_in [[buffer(5)]],
                               device float *state [[buffer(7)]],
                               device float *out [[buffer(8)]],
                               device const uint *p [[buffer(9)]],
                               device const uint *count [[buffer(10)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint key_row = p[0];
    const uint value_dim = p[1];
    const uint group = p[2];
    const uint tokens = count[0];
    const uint conv_dim = p[4];
    const uint value_heads = p[5];
    const uint beta_stride = p[6];
    constexpr uint Rows = 32u;
    constexpr uint Columns = 32u;
    constexpr uint Block = 8u;
    threadgroup float keys[Block * 128u];
    threadgroup float queries[Block * 128u];
    threadgroup float values[Block * Rows];
    threadgroup float gates[Block * 2u];
    const uint groups_per_head = value_dim / Rows;
    const uint head = tgid / groups_per_head;
    const uint row_group = tgid - head * groups_per_head;
    const uint sgid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row_in_tg = sgid * 8u + (lane >> 2u);
    const uint value_row = row_group * Rows + row_in_tg;
    const uint col_group = lane & 3u;
    const uint key_col = col_group * Columns;
    const uint key_head = head / group;
    const uint row_base = row_group * Rows;
    const uint out_stride = value_heads * value_dim;
    device float *matrix = state + head * 128u * value_dim;
    float4 s4[8];
    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
        s4[c] = float4(
            matrix[(key_col + c * 4u) * value_dim + value_row],
            matrix[(key_col + c * 4u + 1u) * value_dim + value_row],
            matrix[(key_col + c * 4u + 2u) * value_dim + value_row],
            matrix[(key_col + c * 4u + 3u) * value_dim + value_row]);
    }
    auto stage = [&](uint start) {
        // Four float4 chunks per thread cover a block's eight 128-wide rows.
        {
            const uint chunk = tid * 4u;
            for (uint part = 0u; part < 4u; ++part) {
                const uint flat = chunk + part;
                const uint token = flat >> 5u;
                const uint col = (flat & 31u) * 4u;
                const uint at = start + token;
                float4 qv = float4(0.0f);
                float4 kv = float4(0.0f);
                if (at < tokens) {
                    const ulong row_at = ulong(at) * key_row + key_head * value_dim + col;
                    qv = *reinterpret_cast<device const float4 *>(q + row_at);
                    kv = *reinterpret_cast<device const float4 *>(k + row_at);
                }
                *reinterpret_cast<threadgroup float4 *>(queries + token * 128u + col) = qv;
                *reinterpret_cast<threadgroup float4 *>(keys + token * 128u + col) = kv;
            }
        }
        if (tid < Block * Rows) {
            const uint vtoken = tid >> 5u;
            const uint vrow = tid & 31u;
            float vv = 0.0f;
            if (start + vtoken < tokens) {
                vv = v[ulong(start + vtoken) * conv_dim + 2u * key_row +
                        head * value_dim + row_base + vrow];
            }
            values[tid] = vv;
        }
        if (tid < Block) {
            const uint at = start + tid;
            float d = 0.0f;
            float inv = 0.0f;
            if (at < tokens) {
                const ulong gate_at = ulong(at) * beta_stride + head;
                d = decay_in[gate_at];
                inv = 1.0f / den_in[gate_at];
            }
            gates[tid] = d;
            gates[Block + tid] = inv;
        }
    };
    for (uint start = 0u; start < tokens; start += Block) {
        stage(start);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint count = min(Block, tokens - start);
        for (uint t = 0u; t < count; ++t) {
            const float d = gates[t];
            const float inv = gates[Block + t];
            const threadgroup float4 *k4 = reinterpret_cast<const threadgroup float4 *>(
                keys + t * 128u + key_col);
            const threadgroup float4 *q4 = reinterpret_cast<const threadgroup float4 *>(
                queries + t * 128u + key_col);
            float4 partial = float4(0.0f);
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                const float4 kv = k4[c];
                s4[c] *= d;
                partial = fma(s4[c], kv, partial);
            }
            float memory = (partial.x + partial.y) + (partial.z + partial.w);
            memory += simd_shuffle_xor(memory, 1u);
            memory += simd_shuffle_xor(memory, 2u);
            const float vv = values[t * Rows + row_in_tg];
            const float delta = (vv - memory) * inv;
            partial = float4(0.0f);
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                const float4 kv = k4[c];
                const float4 qv = q4[c];
                s4[c] = fma(kv, float4(delta), s4[c]);
                partial = fma(s4[c], qv, partial);
            }
            float result = (partial.x + partial.y) + (partial.z + partial.w);
            result += simd_shuffle_xor(result, 1u);
            result += simd_shuffle_xor(result, 2u);
            if (col_group == 0u) {
                out[ulong(start + t) * out_stride + head * value_dim + value_row] = result;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
        matrix[(key_col + c * 4u) * value_dim + value_row] = s4[c].x;
        matrix[(key_col + c * 4u + 1u) * value_dim + value_row] = s4[c].y;
        matrix[(key_col + c * 4u + 2u) * value_dim + value_row] = s4[c].z;
        matrix[(key_col + c * 4u + 3u) * value_dim + value_row] = s4[c].w;
    }
}

kernel void q4_gdn_scan_reg(device const float *q [[buffer(0)]],
                            device const float *k [[buffer(1)]],
                            device const float *v [[buffer(2)]],
                            device const float *a [[buffer(3)]],
                            device const float *b [[buffer(4)]],
                            device const float *a_log [[buffer(5)]],
                            device const float *dt_bias [[buffer(6)]],
                            device float *state [[buffer(7)]],
                            device float *out [[buffer(8)]],
                            device const uint *p [[buffer(9)]],
                            device const uint *count [[buffer(10)]],
                            uint head [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint key_row = p[0];
    const uint value_dim = p[1];
    const uint group = p[2];
    const uint tokens = count[0];
    const uint conv_dim = p[4];
    const uint value_heads = p[5];
    const uint beta_stride = p[6];
    const uint lane = tid % value_dim;
    const uint part = tid / value_dim;
    const uint begin = part * 32u;
    threadgroup float partial[1024];
    threadgroup float summed[1024];
    const uint key_head = head / group;
    device float *matrix = state + head * 128u * value_dim;
    // Hoist the row block once, then write it back after the last token.
    float rows[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        rows[i] = matrix[(begin + i) * value_dim + lane];
    }
    for (uint token = 0; token < tokens; ++token) {
        const float beta = 1.0f / (1.0f + exp(-b[token * beta_stride + head]));
        const float sp = a[token * beta_stride + head] + dt_bias[head];
        const float softplus = sp > 20.0f ? sp : log(1.0f + exp(sp));
        const float decay = exp(-exp(a_log[head]) * softplus);
        device const float *qp = q + token * key_row + key_head * value_dim;
        device const float *kp = k + token * key_row + key_head * value_dim;
        device const float *vp = v + token * conv_dim + 2u * key_row + head * value_dim;
        float kv_mem = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            rows[i] *= decay;
            kv_mem += rows[i] * kp[begin + i];
        }
        partial[tid] = kv_mem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = partial[lane];
        for (uint at = 1u; at < 4u; ++at) {
            total += partial[at * value_dim + lane];
        }
        const float delta = (vp[lane] - total) * beta;
        float result = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            rows[i] += kp[begin + i] * delta;
            result += rows[i] * qp[begin + i];
        }
        summed[tid] = result;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0u) {
            float acc = summed[lane];
            for (uint at = 1u; at < 4u; ++at) {
                acc += summed[at * value_dim + lane];
            }
            out[token * value_heads * value_dim + head * value_dim + lane] = acc;
        }
        // The next token's summed write waits on its first barrier, which part 0 reaches only after this read.
    }
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        matrix[(begin + i) * value_dim + lane] = rows[i];
    }
}

// Grouped RMS norm with a sigmoid gate, in f32 and f16 form.
kernel void q4_gated_norm(device const float *x [[buffer(0)]],
                          device const float *z [[buffer(1)]],
                          device const float *w [[buffer(2)]],
                          device float *out [[buffer(3)]],
                          device half *out_half [[buffer(4)]],
                          device const uint *p [[buffer(7)]],
                          uint tgid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lsize [[threads_per_threadgroup]]) {
    threadgroup float shared[8];
    const uint group = p[0];
    const float eps = as_type<float>(p[1]);
    const uint base = tgid * group;
    float sum = 0.0f;
    for (uint index = tid; index < group; index += lsize) {
        const float value = x[base + index];
        sum += value * value;
    }
    const float scale = (rsqrt(group_sum(sum, shared, tid, lsize) / float(group) + eps));
    for (uint index = tid; index < group; index += lsize) {
        const float value = x[base + index] * scale * w[index];
        const float gated = value * (1.0f / (1.0f + exp(-z[base + index])));
        out[base + index] = gated;
    }
}



// Decode attention for every query head, online softmax over the cached rows.
kernel void q4_attn_decode(device const float *query_in [[buffer(0)]],
                           device const float *gate_in [[buffer(1)]],
                           device const half *keys [[buffer(2)]],
                           device const half *values [[buffer(3)]],
                           device float *out [[buffer(4)]],
                           device half *out_half [[buffer(5)]],
                           device const uint *p [[buffer(6)]],
                           device const uint *c [[buffer(7)]],
                           uint head [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const uint head_dim = p[0];
    const uint heads = p[1];
    const uint kv_heads = p[2];
    const uint kv_dim = p[3];
    const uint len = c[0];
    const uint group = heads / kv_heads;
    const uint kv_head = head / group;
    const uint lane = tid & 31u;
    const uint part = tid >> 5;
    // Eight warps split the positions, then a fixed-order combine merges them.
    // Eight dims per lane is exactly head_dim 256 over the 32 lanes.
    const uint wide = head_dim >> 5;
    device const float *query = query_in + head * head_dim + lane * wide;
    device const float *gate = gate_in + head * head_dim * 2 + head_dim + lane * wide;
    const float scale = 1.0f / sqrt(float(head_dim));
    float acc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        acc[i] = 0.0f;
    }
    float running_max = -1e30f;
    float running_sum = 0.0f;
    for (uint position = part; position < len; position += 8u) {
        device const half *row = keys + position * kv_dim + kv_head * head_dim + lane * wide;
        float dot = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            dot += query[i] * float(row[i]);
        }
        const float score = simd_sum(dot) * scale;
        const float next_max = max(running_max, score);
        const float correction = exp(running_max - next_max);
        const float weight = exp(score - next_max);
        running_sum = running_sum * correction + weight;
        running_max = next_max;
        device const half *vr = values + position * kv_dim + kv_head * head_dim + lane * wide;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            acc[i] = acc[i] * correction + weight * float(vr[i]);
        }
    }
    // Each warp keeps a partial softmax, so merge them in a fixed order.
    threadgroup float partial[2048];
    threadgroup float rows_max[256];
    threadgroup float rows_sum[256];
    const uint slot = part * 32u + lane;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        partial[slot * 8u + i] = acc[i];
    }
    rows_max[slot] = running_max;
    rows_sum[slot] = running_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0u) {
        float top = rows_max[lane];
        #pragma unroll
        for (uint other = 1; other < 8u; ++other) {
            top = max(top, rows_max[other * 32u + lane]);
        }
        float total = 0.0f;
        float merged[8];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            merged[i] = 0.0f;
        }
        #pragma unroll
        for (uint other = 0; other < 8u; ++other) {
            const uint at = other * 32u + lane;
            const float weight = exp(rows_max[at] - top);
            total += rows_sum[at] * weight;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                merged[i] += partial[at * 8u + i] * weight;
            }
        }
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            const float value = merged[i] / total;
            // The output gate is part of the result, so both copies carry it.
            const float gated = value * (1.0f / (1.0f + exp(-gate[i])));
            out[head * head_dim + lane * wide + i] = gated;
        }
    }
}

// Top-k over the router logits, renormalized softmax, and the shared gate.
// Single-warp expert routing: pick top-k logits, normalize and gate the shared expert.
kernel void q4_moe_route(device const float *router_logits [[buffer(0)]],
                         device const float *shared_logit [[buffer(1)]],
                         device uint *chosen [[buffer(2)]],
                         device float *wts [[buffer(3)]],
                         device float *shared_scale [[buffer(4)]],
                         device const uint *p [[buffer(5)]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint experts = p[0];
    const uint top_k = p[1];
    const uint per_lane = min(experts / 32u, 8u);
    float mine[8];
    for (uint i = 0u; i < 8u; ++i) {
        mine[i] = i < per_lane ? router_logits[lane * per_lane + i] : -3.4e38f;
    }
    float vals[8];
    uint ids[8];
    for (uint round = 0u; round < top_k; ++round) {
        float best = -3.4e38f;
        uint slot = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            if (mine[i] > best) {
                best = mine[i];
                slot = i;
            }
        }
        const float top = simd_max(best);
        const uint who = simd_min(best == top ? lane : 32u);
        const uint here = who * per_lane + slot;
        const uint winner = simd_max(lane == who ? here : 0u);
        if (lane == who) {
            mine[slot] = -3.4e38f;
        }
        vals[round] = top;
        ids[round] = winner;
    }
    if (lane == 0u) {
        float total = 0.0f;
        for (uint round = 0u; round < top_k; ++round) {
            chosen[round] = ids[round];
            total += exp(vals[round] - vals[0]);
        }
        for (uint round = 0u; round < top_k; ++round) {
            wts[round] = exp(vals[round] - vals[0]) / total;
        }
        shared_scale[0] = 1.0f / (1.0f + exp(-shared_logit[0]));
    }
}

kernel void q4_moe_gateup_act(device const uint *gate_packed [[buffer(0)]],
                              device const ushort *gate_scales [[buffer(1)]],
                              device const ushort *gate_biases [[buffer(2)]],
                              device const uint *up_packed [[buffer(3)]],
                              device const ushort *up_scales [[buffer(4)]],
                              device const ushort *up_biases [[buffer(5)]],
                              device const float *x [[buffer(6)]],
                              device float *out [[buffer(7)]],
                              device const uint *p [[buffer(8)]],
                              device uint *chosen [[buffer(9)]],
                              device const uint *shared_gate_packed [[buffer(10)]],
                              device const ushort *shared_gate_scales [[buffer(11)]],
                              device const ushort *shared_gate_biases [[buffer(12)]],
                              device const uint *shared_up_packed [[buffer(13)]],
                              device const ushort *shared_up_scales [[buffer(14)]],
                              device const ushort *shared_up_biases [[buffer(15)]],
                              device const float *router_logits [[buffer(16)]],
                              device const float *shared_logit [[buffer(17)]],
                              device float *wts [[buffer(18)]],
                              device float *shared_scale [[buffer(19)]],
                              device const uint *slot_of [[buffer(20)]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint cols = p[1];
    const uint group = p[2];
    const uint inter = p[3];
    const uint top_k = p[4];
    const uint experts = p[5];
    const uint blocks = rows / 8u;
    const uint expert = tgid / blocks;
    if (expert > top_k) {
        return;
    }
    const uint base = (tgid % blocks) * 8u + sgid * 2u;
    const uint rowA = base;
    const uint rowB = base + 1u;
    const uint rA = rowA < rows ? rowA : 0u;
    const uint rB = rowB < rows ? rowB : 0u;
    const uint last = expert == top_k;
    const uint slot = last ? 0u : min(slot_of[chosen[expert]], experts - 1u);
    const uint ebase = last ? 0u : slot * inter;
    device const uint *gp = last ? shared_gate_packed : gate_packed;
    device const ushort *gs = last ? shared_gate_scales : gate_scales;
    device const ushort *gb = last ? shared_gate_biases : gate_biases;
    device const uint *up = last ? shared_up_packed : up_packed;
    device const ushort *us = last ? shared_up_scales : up_scales;
    device const ushort *ub = last ? shared_up_biases : up_biases;
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint nblocks = words >> 2;
    const uint atA = ebase + rA;
    const uint atB = ebase + rB;
    device const uint4 *wgA = reinterpret_cast<device const uint4 *>(gp + atA * words);
    device const uint4 *wgB = reinterpret_cast<device const uint4 *>(gp + atB * words);
    device const uint4 *wuA = reinterpret_cast<device const uint4 *>(up + atA * words);
    device const uint4 *wuB = reinterpret_cast<device const uint4 *>(up + atB * words);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float gA = 0.0f, uA = 0.0f, gB = 0.0f, uB = 0.0f;
#define Q4_N4(W, SH) q4_quad((W), (SH))
    for (uint at = lane; at < nblocks; at += 32u) {
        const uint4 wgA4 = wgA[at];
        const uint4 wgB4 = wgB[at];
        const uint4 wuA4 = wuA[at];
        const uint4 wuB4 = wuB[at];
        const uint grp = at >> 1u;
        const float sGA = bf16_value(gs[atA * groups + grp]);
        const float bGA = bf16_value(gb[atA * groups + grp]);
        const float sGB = bf16_value(gs[atB * groups + grp]);
        const float bGB = bf16_value(gb[atB * groups + grp]);
        const float sUA = bf16_value(us[atA * groups + grp]);
        const float bUA = bf16_value(ub[atA * groups + grp]);
        const float sUB = bf16_value(us[atB * groups + grp]);
        const float bUB = bf16_value(ub[atB * groups + grp]);
#define GO(C, A, B, SH) { \
            const float4 xv = x4[at * 8u + (C)]; \
            gA += dot(Q4_N4((wgA4.A), SH) * sGA + bGA, xv); \
            uA += dot(Q4_N4((wuA4.A), SH) * sUA + bUA, xv); \
            gB += dot(Q4_N4((wgB4.A), SH) * sGB + bGB, xv); \
            uB += dot(Q4_N4((wuB4.A), SH) * sUB + bUB, xv); }
        GO(0, x, x, 0u)
        GO(1, x, x, 16u)
        GO(2, y, y, 0u)
        GO(3, y, y, 16u)
        GO(4, z, z, 0u)
        GO(5, z, z, 16u)
        GO(6, w, w, 0u)
        GO(7, w, w, 16u)
#undef GO
    }
#undef Q4_N4
    gA = simd_sum(gA);
    uA = simd_sum(uA);
    gB = simd_sum(gB);
    uB = simd_sum(uB);
    if (lane == 0u) {
        if (rowA < rows) {
            out[expert * inter + rowA] = (gA / (1.0f + exp(-gA))) * uA;
        }
        if (rowB < rows) {
            out[expert * inter + rowB] = (gB / (1.0f + exp(-gB))) * uB;
        }
    }
}

kernel void q4_moe_down(device const uint *packed [[buffer(0)]],
                        device const ushort *scales [[buffer(1)]],
                        device const ushort *biases [[buffer(2)]],
                        device const float *act [[buffer(3)]],
                        device const uint *chosen [[buffer(4)]],
                        device const float *wts [[buffer(5)]],
                        device float *out [[buffer(6)]],
                        device const uint *p [[buffer(7)]],
                        device const uint *shared_packed [[buffer(8)]],
                        device const ushort *shared_scales [[buffer(9)]],
                        device const ushort *shared_biases [[buffer(10)]],
                        device const float *shared_scale [[buffer(11)]],
                        device float *hidden [[buffer(12)]],
                        device const float *inject [[buffer(13)]],
                        device const uint *slot_of [[buffer(14)]],
                        uint tgid [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint cols = p[1];
    const uint group = p[2];
    const uint inter = p[3];
    const uint top_k = p[4];
    const uint hc = p[5];
    const uint experts = p[6];
    const uint side = lane >> 4u;
    const uint sub = lane & 15u;
    const uint halfwarp = sgid * 2u + side;
    const uint rowA = tgid * 16u + halfwarp * 2u;
    const uint rowB = rowA + 1u;
    const float4 inject4 = float4(inject[0], inject[1], inject[2], inject[3]);
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint nblocks = words >> 2;
    const uint atA_row = rowA < rows ? rowA : 0u;
    const uint atB_row = rowB < rows ? rowB : 0u;
    float accA = 0.0f;
    float accB = 0.0f;
    for (uint expert = 0; expert <= top_k; ++expert) {
        const uint last = expert == top_k;
        const uint slot = last ? 0u : min(slot_of[chosen[expert]], experts - 1u);
        const uint baseA = last ? atA_row : slot * rows + atA_row;
        const uint baseB = last ? atB_row : slot * rows + atB_row;
        device const uint4 *wA = reinterpret_cast<device const uint4 *>(
            (last ? shared_packed : packed) + baseA * words);
        device const uint4 *wB = reinterpret_cast<device const uint4 *>(
            (last ? shared_packed : packed) + baseB * words);
        device const ushort *sA = (last ? shared_scales : scales) + baseA * groups;
        device const ushort *sB = (last ? shared_scales : scales) + baseB * groups;
        device const ushort *bA = (last ? shared_biases : biases) + baseA * groups;
        device const ushort *bB = (last ? shared_biases : biases) + baseB * groups;
        const device float *xv = act + expert * inter;
        const float weight = last ? shared_scale[0] : wts[expert];
        float dotA = 0.0f;
        float dotB = 0.0f;
        const uint at = sub;
        const uint grp = at >> 1u;
        const uint4 wa = wA[at];
        const uint4 wb = wB[at];
        const float sa = bf16_value(sA[grp]);
        const float ba = bf16_value(bA[grp]);
        const float sb = bf16_value(sB[grp]);
        const float bb = bf16_value(bB[grp]);
        const device float4 *x4 = reinterpret_cast<const device float4 *>(xv + at * 32u);
#define Q4_N4(W, SH) q4_quad((W), (SH))
#define DOWN_CHUNK(C, WA, WB, SH) { \
            const float4 xx = x4[(C)]; \
            dotA += dot(Q4_N4((WA), SH) * sa + ba, xx); \
            dotB += dot(Q4_N4((WB), SH) * sb + bb, xx); }
        DOWN_CHUNK(0, wa.x, wb.x, 0u)
        DOWN_CHUNK(1, wa.x, wb.x, 16u)
        DOWN_CHUNK(2, wa.y, wb.y, 0u)
        DOWN_CHUNK(3, wa.y, wb.y, 16u)
        DOWN_CHUNK(4, wa.z, wb.z, 0u)
        DOWN_CHUNK(5, wa.z, wb.z, 16u)
        DOWN_CHUNK(6, wa.w, wb.w, 0u)
        DOWN_CHUNK(7, wa.w, wb.w, 16u)
#undef DOWN_CHUNK
#undef Q4_N4
        accA += dotA * weight;
        accB += dotB * weight;
    }
    accA += simd_shuffle_xor(accA, 1u);
    accA += simd_shuffle_xor(accA, 2u);
    accA += simd_shuffle_xor(accA, 4u);
    accA += simd_shuffle_xor(accA, 8u);
    accB += simd_shuffle_xor(accB, 1u);
    accB += simd_shuffle_xor(accB, 2u);
    accB += simd_shuffle_xor(accB, 4u);
    accB += simd_shuffle_xor(accB, 8u);
    if (sub == 0u) {
        if (rowA < rows) {
            out[rowA] = accA;
            if (hc == 4u) {
                hidden[rowA] = hidden[rowA] + accA * inject4.x;
                hidden[rows + rowA] = hidden[rows + rowA] + accA * inject4.y;
                hidden[2u * rows + rowA] = hidden[2u * rows + rowA] + accA * inject4.z;
                hidden[3u * rows + rowA] = hidden[3u * rows + rowA] + accA * inject4.w;
            }
        }
        if (rowB < rows) {
            out[rowB] = accB;
            if (hc == 4u) {
                hidden[rowB] = hidden[rowB] + accB * inject4.x;
                hidden[rows + rowB] = hidden[rows + rowB] + accB * inject4.y;
                hidden[2u * rows + rowB] = hidden[2u * rows + rowB] + accB * inject4.z;
                hidden[3u * rows + rowB] = hidden[3u * rows + rowB] + accB * inject4.w;
            }
        }
    }
}

// hidden[c][j] += routed[j] * inject[c], closing the MoE block.

// PLE gate: norm the key and query copies, project each onto a scalar gate, and
// keep the four per-copy RMS scales the convolution stage needs.
kernel void q4_ple_gate(device const float *key [[buffer(0)]],
                        device const float *hidden [[buffer(1)]],
                        device const float *norm_key [[buffer(2)]],
                        device const float *norm_query [[buffer(3)]],
                        device const float *value [[buffer(4)]],
                        device float *gated [[buffer(5)]],
                        device float *rms [[buffer(6)]],
                        device const uint *p [[buffer(7)]],
                        uint copy [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lsize [[threads_per_threadgroup]]) {
    threadgroup float shared[8];
    const uint width = p[0];
    const float eps = as_type<float>(p[1]);
    const uint base = copy * width;
    float key_sum = 0.0f;
    float hidden_sum = 0.0f;
    float gated_sum = 0.0f;
    for (uint index = tid; index < width; index += lsize) {
        const float k = key[base + index];
        const float h = hidden[base + index];
        key_sum += k * k;
        hidden_sum += h * h;
    }
    key_sum = group_sum(key_sum, shared, tid, lsize);
    hidden_sum = group_sum(hidden_sum, shared, tid, lsize);
    const float key_scale = (rsqrt(key_sum / float(width) + eps));
    const float hidden_scale = (rsqrt(hidden_sum / float(width) + eps));
    float dot = 0.0f;
    for (uint index = tid; index < width; index += lsize) {
        dot += (key[base + index] * key_scale * norm_key[base + index])
             * (hidden[base + index] * hidden_scale * norm_query[base + index]);
    }
    dot = group_sum(dot, shared, tid, lsize);
    // The gate is the signed square root of the mean dot, squashed by sigmoid.
    float gate = dot / sqrt(float(width));
    gate = copysign(sqrt(max(fabs(gate), 1e-6f)), gate);
    gate = 1.0f / (1.0f + exp(-gate));
    for (uint index = tid; index < width; index += lsize) {
        const float gated_value = gate * value[index];
        gated[base + index] = gated_value;
        gated_sum += gated_value * gated_value;
    }
    gated_sum = group_sum(gated_sum, shared, tid, lsize);
    if (tid == 0) {
        rms[copy] = (rsqrt(gated_sum / float(width) + eps));
    }
}

// PLE short convolution: per-channel taps read the last `history` normalised
// inputs, then the residual is added back into the hidden state.
kernel void q4_ple_conv(device const float *gated [[buffer(0)]],
                        device const float *rms [[buffer(1)]],
                        device const float *norm_conv [[buffer(2)]],
                        device const float *weight [[buffer(3)]],
                        device float *state [[buffer(4)]],
                        device float *hidden [[buffer(5)]],
                        device const uint *p [[buffer(7)]],
                        uint tid [[thread_position_in_grid]]) {
    const uint width = p[0];
    const uint group = p[1];
    const uint taps = p[2];
    const uint dilation = p[3];
    const uint history = p[4];
    if (tid >= width) {
        return;
    }
    const float normed = gated[tid] * rms[tid / group] * norm_conv[tid];
    float sum = weight[tid * taps + taps - 1] * normed;
    for (uint tap = 0; tap < taps - 1; ++tap) {
        sum += weight[tid * taps + tap] * state[tap * dilation * width + tid];
    }
    const float value = sum / (1.0f + exp(-sum));
    hidden[tid] += gated[tid] + value;
    for (uint slot = 0; slot + 1 < history; ++slot) {
        state[slot * width + tid] = state[(slot + 1) * width + tid];
    }
    state[(history - 1) * width + tid] = normed;
}

// One 4-bit matrix, x from a persistent buffer, y straight into a buffer.
#define Q4_CHUNK(C, WA, WB, SH) { \
    const float4 xv = x4[at * 8u + (C)]; \
    const uint wuA = (WA); \
    const uint wuB = (WB); \
    const float4 qa = q4_quad(wuA, (SH)); \
    const float4 qb = q4_quad(wuB, (SH)); \
    accA += dot(qa * sa + ba, xv); \
    accB += dot(qb * sb + bb, xv); }
#define Q4_PAIR_LOOP() \
    float accA = 0.0f; \
    float accB = 0.0f; \
    for (uint at = lane; at < nblocks; at += 32u) { \
        const uint4 wa = wA[at]; \
        const uint4 wb = wB[at]; \
        const uint grp = at >> 1u; \
        const float sa = bf16_value(sA[grp]); \
        const float ba = bf16_value(bA[grp]); \
        const float sb = bf16_value(sB[grp]); \
        const float bb = bf16_value(bB[grp]); \
        Q4_CHUNK(0, wa.x, wb.x, 0u) \
        Q4_CHUNK(1, wa.x, wb.x, 16u) \
        Q4_CHUNK(2, wa.y, wb.y, 0u) \
        Q4_CHUNK(3, wa.y, wb.y, 16u) \
        Q4_CHUNK(4, wa.z, wb.z, 0u) \
        Q4_CHUNK(5, wa.z, wb.z, 16u) \
        Q4_CHUNK(6, wa.w, wb.w, 0u) \
        Q4_CHUNK(7, wa.w, wb.w, 16u) \
    } \
    accA = simd_sum(accA); \
    accB = simd_sum(accB)

kernel void q4_gemv(device const uint *packed [[buffer(0)]],
                    device const ushort *scales [[buffer(1)]],
                    device const ushort *biases [[buffer(2)]],
                    device const float *x [[buffer(3)]],
                    device float *y [[buffer(4)]],
                    device const uint *p [[buffer(5)]],
                    uint tgid [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint nblocks = words >> 2;
    const uint rowA = tgid * 16u + sgid * 2u;
    const uint rowB = rowA + 1u;
    const uint rA = min(rowA, rows - 1u);
    const uint rB = min(rowB, rows - 1u);
    device const uint4 *wA = reinterpret_cast<device const uint4 *>(packed + rA * words);
    device const uint4 *wB = reinterpret_cast<device const uint4 *>(packed + rB * words);
    device const ushort *sA = scales + rA * groups;
    device const ushort *sB = scales + rB * groups;
    device const ushort *bA = biases + rA * groups;
    device const ushort *bB = biases + rB * groups;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    Q4_PAIR_LOOP();
    if (lane == 0u) {
        if (rowA < rows) y[rowA] = accA;
        if (rowB < rows) y[rowB] = accB;
    }
}

// Router GEMV: the expert matrix stays in f32, so no unpacking. One extra
// threadgroup scores the shared expert's single 4-bit gate row.
kernel void q4_router_gemv(device const float *w [[buffer(0)]],
                           device const float *x [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           device const uint *p [[buffer(3)]],
                           device const uint *scalar_packed [[buffer(4)]],
                           device const ushort *scalar_scales [[buffer(5)]],
                           device const ushort *scalar_biases [[buffer(6)]],
                           device float *shared [[buffer(7)]],
                           uint tgid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint rows = p[1];
    const uint group = p[2];
    const uint blocks = (rows + 3u) / 4u;
    // The shared gate is one row, so it gets one threadgroup of its own.
    if (tgid == blocks) {
        const uint words = cols >> 3;
        const float value = simd_sum(q4_row(
            reinterpret_cast<device const uint4 *>(scalar_packed),
            scalar_scales,
            scalar_biases,
            x,
            lane,
            words >> 2,
            group >> 3));
        if (lane == 0u && sgid == 0u) {
            shared[0] = value;
        }
        return;
    }
    const uint row = tgid * 4u + sgid;
    if (row >= rows) {
        return;
    }
    // Four interleaved quads keep enough loads in flight to cover DRAM latency.
    device const float4 *wrow = reinterpret_cast<device const float4 *>(w + row * cols);
    device const float4 *xin = reinterpret_cast<device const float4 *>(x);
    const uint quads = cols >> 2;
    float4 acc = float4(0.0f);
    uint i = lane;
    for (; i + 96u < quads; i += 128u) {
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            const uint at = i + step * 32u;
            acc += wrow[at] * xin[at];
        }
    }
    for (; i < quads; i += 32u) {
        acc += wrow[i] * xin[i];
    }
    const float total = simd_sum(acc.x + acc.y + acc.z + acc.w);
    if (lane == 0u) {
        y[row] = total;
    }
}

// Six matrices that share one input vector, in a single dispatch.
// Each segment names its own weight slots through the plan table, which keeps
// the driver out of the way and lets the memory system see one long stream.
kernel void q4_gemv_batch(device const uint *packed0 [[buffer(0)]],
                          device const uint *packed1 [[buffer(1)]],
                          device const uint *packed2 [[buffer(2)]],
                          device const uint *packed3 [[buffer(3)]],
                          device const uint *packed4 [[buffer(4)]],
                          device const uint *packed5 [[buffer(5)]],
                          device const ushort *scales0 [[buffer(6)]],
                          device const ushort *scales1 [[buffer(7)]],
                          device const ushort *scales2 [[buffer(8)]],
                          device const ushort *scales3 [[buffer(9)]],
                          device const ushort *scales4 [[buffer(10)]],
                          device const ushort *scales5 [[buffer(11)]],
                          device const ushort *biases0 [[buffer(12)]],
                          device const ushort *biases1 [[buffer(13)]],
                          device const ushort *biases2 [[buffer(14)]],
                          device const ushort *biases3 [[buffer(15)]],
                          device const ushort *biases4 [[buffer(16)]],
                          device const ushort *biases5 [[buffer(17)]],
                          device float *out0 [[buffer(18)]],
                          device float *out1 [[buffer(19)]],
                          device float *out2 [[buffer(20)]],
                          device float *out3 [[buffer(21)]],
                          device float *out4 [[buffer(22)]],
                          device float *out5 [[buffer(23)]],
                          device const float *x [[buffer(24)]],
                          device const uint *segs [[buffer(25)]],
                          device const uint *plan [[buffer(26)]],
                          device const uint *p [[buffer(27)]],
                          uint tgid [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint entry = plan[tgid];
    const uint seg = entry >> 16;
    const uint block = entry & 0xFFFFu;
    device const uint *segp = segs + seg * 5u;
    // The segment is uniform per threadgroup, so a switch beats a select chain.
    device const uint *packed;
    device const ushort *scales;
    device const ushort *biases;
    device float *out;
    switch (seg) {
        case 0u: packed = packed0; scales = scales0; biases = biases0; out = out0; break;
        case 1u: packed = packed1; scales = scales1; biases = biases1; out = out1; break;
        case 2u: packed = packed2; scales = scales2; biases = biases2; out = out2; break;
        case 3u: packed = packed3; scales = scales3; biases = biases3; out = out3; break;
        case 4u: packed = packed4; scales = scales4; biases = biases4; out = out4; break;
        default: packed = packed5; scales = scales5; biases = biases5; out = out5; break;
    }
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint nblocks = words >> 2;
    const uint rowA = block * 16u + sgid * 2u;
    const uint rowB = rowA + 1u;
    const uint rows = segp[0];
    const uint rA = min(rowA, rows - 1u);
    const uint rB = min(rowB, rows - 1u);
    device const uint4 *wA = reinterpret_cast<device const uint4 *>(packed + segp[1] + rA * words);
    device const uint4 *wB = reinterpret_cast<device const uint4 *>(packed + segp[1] + rB * words);
    device const ushort *sA = scales + segp[2] + rA * groups;
    device const ushort *sB = scales + segp[2] + rB * groups;
    device const ushort *bA = biases + segp[3] + rA * groups;
    device const ushort *bB = biases + segp[3] + rB * groups;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    Q4_PAIR_LOOP();
    if (lane == 0u) {
        if (rowA < rows) out[segp[4] + rowA] = accA;
        if (rowB < rows) out[segp[4] + rowB] = accB;
    }
}

#undef Q4_CHUNK
#undef Q4_PAIR_LOOP

// Q head and KV head normalisation in one dispatch; the branch is per group.
kernel void q4_attn_qkv(device const float *q [[buffer(0)]],
                        device const float *qw [[buffer(1)]],
                        device float *qn [[buffer(2)]],
                        device const float *k [[buffer(3)]],
                        device const float *v [[buffer(4)]],
                        device const float *kw [[buffer(5)]],
                        device half *keys [[buffer(6)]],
                        device half *values [[buffer(7)]],
                        device const uint *p [[buffer(8)]],
                        device const uint *c [[buffer(9)]],
                        uint tgid [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lsize [[threads_per_threadgroup]]) {
    threadgroup float shared[8];
    const uint head_dim = p[0];
    const uint rotary = p[1];
    const float theta = as_type<float>(p[2]);
    const uint kv_dim = p[3];
    const uint heads = p[4];
    const uint position = c[0];
    const uint half_dim = rotary / 2;
    // Query heads come first, then the KV heads use the same rotation.
    if (tgid < heads) {
        device const float *src = q + tgid * head_dim * 2;
        device float *dst = qn + tgid * head_dim;
        float sum = 0.0f;
        for (uint index = tid; index < head_dim; index += lsize) {
            sum += src[index] * src[index];
        }
        const float scale = (rsqrt(group_sum(sum, shared, tid, lsize) / float(head_dim) + 1e-6f));
        for (uint index = tid; index < head_dim; index += lsize) {
            dst[index] = src[index] * scale * qw[index];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < half_dim) {
            const float inv = powr(theta, float(2 * tid) / float(rotary));
            const float angle = float(position) / inv;
            const float sine = sin(angle);
            const float cosine = cos(angle);
            const float first = dst[tid];
            const float second = dst[tid + half_dim];
            dst[tid] = first * cosine - second * sine;
            dst[tid + half_dim] = second * cosine + first * sine;
        }
        return;
    }
    const uint head = tgid - heads;
    device const float *ksrc = k + head * head_dim;
    device half *kdst = keys + position * kv_dim + head * head_dim;
    float sum = 0.0f;
    for (uint index = tid; index < head_dim; index += lsize) {
        sum += ksrc[index] * ksrc[index];
    }
    const float scale = (rsqrt(group_sum(sum, shared, tid, lsize) / float(head_dim) + 1e-6f));
    for (uint index = tid; index < head_dim; index += lsize) {
        kdst[index] = half(ksrc[index] * scale * kw[index]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < half_dim) {
        const float inv = powr(theta, float(2 * tid) / float(rotary));
        const float angle = float(position) / inv;
        const float sine = sin(angle);
        const float cosine = cos(angle);
        const float first = float(kdst[tid]);
        const float second = float(kdst[tid + half_dim]);
        kdst[tid] = half(first * cosine - second * sine);
        kdst[tid + half_dim] = half(second * cosine + first * sine);
    }
    for (uint index = tid; index < head_dim; index += lsize) {
        values[position * kv_dim + head * head_dim + index] = half(v[head * head_dim + index]);
    }
}

// Decodes one 32-input block of a 4-bit row against up to R rows of f32 input.
template <uint R>
inline void q4_block_rows(device const uint4 *wrow,
                          device const ushort *srow,
                          device const ushort *brow,
                          device const float *x,
                          uint tree_rows,
                          uint x_stride,
                          uint at,
                          uint words_per_group,
                          thread float *sums) {
    const uint4 block = wrow[at];
    const uint g = (at << 2u) / words_per_group;
    const float scale = bf16_value(srow[g]);
    const float bias = bf16_value(brow[g]);
    const uint base = at << 5u;
    #pragma unroll
    for (uint b = 0u; b < 4u; ++b) {
        const uint word = block[b];
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            const float4 wv = q4_quad(word, 16u * h) * scale + bias;
            const uint xoff = base + (b << 3u) + 4u * h;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= tree_rows) break;
                const float4 xv = *reinterpret_cast<device const float4 *>(
                    x + ulong(r) * x_stride + xoff);
                sums[r] += dot(wv, xv);
            }
        }
    }
}

// Number of output slots the tree hyper down pass writes: lowrank plus inject copies.
kernel void q4_hyper_down_tree(device const uint *packed [[buffer(0)]],
                               device const ushort *scales [[buffer(1)]],
                               device const ushort *biases [[buffer(2)]],
                               device const float *x [[buffer(3)]],
                               device float *up [[buffer(4)]],
                               device float *inject [[buffer(5)]],
                               constant uint *p [[buffer(6)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint out_rows = p[2];
    const uint lowrank = p[3];
    const uint hc = p[4];
    const uint tree_rows = p[5];
    const uint x_stride = p[6];
    const uint side = tid >> 7u;
    const uint lane = tid & 127u;
    const uint row = tgid * 2u + side;
    const bool valid = row < out_rows;
    const uint words = cols >> 3u;
    const uint nblocks = words >> 2u;
    const uint groups = cols / group;
    const uint words_per_group = group >> 3u;
    float sums[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) sums[r] = 0.0f;
    if (valid) {
        device const uint4 *wrow = reinterpret_cast<device const uint4 *>(
            packed + ulong(row) * words);
        device const ushort *srow = scales + ulong(row) * groups;
        device const ushort *brow = biases + ulong(row) * groups;
        for (uint b = lane; b < nblocks; b += 128u) {
            q4_block_rows<8>(wrow, srow, brow, x, tree_rows, x_stride, b,
                             words_per_group, sums);
        }
    }
    threadgroup float shared[2u * 8u * 4u];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        if (r >= tree_rows) break;
        const float total = simd_sum(sums[r]);
        if ((lane & 31u) == 0u) {
            shared[side * 32u + r * 4u + (lane >> 5u)] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && valid) {
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r >= tree_rows) break;
            float total = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) total += shared[side * 32u + r * 4u + w];
            const float value = total * (1.0f / float(hc));
            if (row < lowrank) {
                up[ulong(r) * lowrank + row] = value / (1.0f + exp(-value));
            } else if (row < lowrank + hc) {
                inject[ulong(r) * hc + (row - lowrank)] = 2.0f / (1.0f + exp(-value));
            }
        }
    }
}

kernel void q4_hyper_up_mix_tree(device const uint *packed [[buffer(0)]],
                                 device const ushort *scales [[buffer(1)]],
                                 device const ushort *biases [[buffer(2)]],
                                 device const float *x [[buffer(3)]],
                                 device const float *normed [[buffer(4)]],
                                 device float *out [[buffer(5)]],
                                 device half *out_half [[buffer(6)]],
                                 constant uint *p [[buffer(7)]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint hidden = p[2];
    const uint hc = p[3];
    const uint tree_rows = p[4];
    const uint wide = p[5];
    const uint slot = tid >> 2u;
    const uint part = tid & 3u;
    const uint copy = slot >> 5u;
    const uint local = slot & 31u;
    const uint index = tgid * 32u + local;
    const uint row = copy * hidden + index;
    const bool valid = copy < hc && index < hidden;
    const uint words = cols >> 3u;
    const uint nblocks = words >> 2u;
    const uint groups = cols / group;
    const uint words_per_group = group >> 3u;
    float sums[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) sums[r] = 0.0f;
    if (valid) {
        device const uint4 *wrow = reinterpret_cast<device const uint4 *>(
            packed + ulong(row) * words);
        device const ushort *srow = scales + ulong(row) * groups;
        device const ushort *brow = biases + ulong(row) * groups;
        for (uint b = part; b < nblocks; b += 4u) {
            q4_block_rows<8>(wrow, srow, brow, x, tree_rows, cols, b,
                             words_per_group, sums);
        }
    }
    threadgroup float shared[8u * 4u * 32u];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        if (r >= tree_rows) break;
        sums[r] += simd_shuffle_xor(sums[r], 1u);
        sums[r] += simd_shuffle_xor(sums[r], 2u);
        if (part == 0u && valid) {
            const float gate = 1.0f / (1.0f + exp(-sums[r]));
            shared[(r * hc + copy) * 32u + local] =
                gate * normed[ulong(r) * wide + row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0u && copy == 0u && index < hidden) {
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r >= tree_rows) break;
            float total = 0.0f;
            for (uint c = 0u; c < hc; ++c) {
                total += shared[(r * hc + c) * 32u + local];
            }
            const float value = total / float(hc);
            out[ulong(r) * hidden + index] = value;
            out_half[ulong(r) * hidden + index] = half(value);
        }
    }
}

// Pair-word dequant for natural tiled expert planes.
inline float4 q4f_quad_pairs(uint w, uint high) {
    const uint shift = high != 0u ? 8u : 0u;
    const uint p0 = ((w >> shift) & 0x000F000Fu) | 0x64006400u;
    const uint p1 = ((w >> (shift + 4u)) & 0x000F000Fu) | 0x64006400u;
    const half2 c0 = as_type<half2>(p0) - half2(1024.0h);
    const half2 c1 = as_type<half2>(p1) - half2(1024.0h);
    return float4(float2(c0), float2(c1));
}

kernel void q4_moe_gateup_act_tiled(device const uint4 *gate_plane [[buffer(0)]],
                                    device const uint *gate_meta [[buffer(1)]],
                                    device const uint4 *up_plane [[buffer(2)]],
                                    device const uint *up_meta [[buffer(3)]],
                                    device const float *x [[buffer(4)]],
                                    device float *out [[buffer(5)]],
                                    device const uint *p [[buffer(6)]],
                                    device uint *chosen [[buffer(7)]],
                                    device const uint4 *sg_plane [[buffer(8)]],
                                    device const uint *sg_meta [[buffer(9)]],
                                    device const uint4 *su_plane [[buffer(10)]],
                                    device const uint *su_meta [[buffer(11)]],
                                    device const float *router_logits [[buffer(12)]],
                                    device const float *shared_logit [[buffer(13)]],
                                    device float *wts [[buffer(14)]],
                                    device float *shared_scale [[buffer(15)]],
                                    device const uint *slot_of [[buffer(16)]],
                                    uint tgid [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint cols = p[1];
    const uint inter = p[3];
    const uint top_k = p[4];
    const uint experts = p[5];
    const uint blocks = rows / 8u;
    const uint expert = tgid / blocks;
    if (expert > top_k) return;
    const uint base = (tgid % blocks) * 8u + sgid * 2u;
    const uint rowA = base;
    const uint rowB = base + 1u;
    const uint rA = rowA < rows ? rowA : 0u;
    const uint rB = rowB < rows ? rowB : 0u;
    const uint last = expert == top_k;
    const uint slot = last ? 0u : min(slot_of[chosen[expert]], experts - 1u);
    const uint ebase = last ? 0u : slot * inter;
    device const uint4 *gp = last ? sg_plane : gate_plane;
    device const uint *gm = last ? sg_meta : gate_meta;
    device const uint4 *up = last ? su_plane : up_plane;
    device const uint *um = last ? su_meta : up_meta;
    const uint groups = cols >> 5u;
    const uint units = cols >> 6u;
    const uint nblocks = groups;
    const uint atA = ebase + rA;
    const uint atB = ebase + rB;
    const uint tileA = atA >> 6u;
    const uint rowIA = atA & 63u;
    const uint tileB = atB >> 6u;
    const uint rowIB = atB & 63u;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float gA = 0.0f, uA = 0.0f, gB = 0.0f, uB = 0.0f;
    for (uint at = lane; at < nblocks; at += 32u) {
        const uint4 wgA4 = gp[(ulong(tileA) * groups + at) * 64ul + rowIA];
        const uint4 wgB4 = gp[(ulong(tileB) * groups + at) * 64ul + rowIB];
        const uint4 wuA4 = up[(ulong(tileA) * groups + at) * 64ul + rowIA];
        const uint4 wuB4 = up[(ulong(tileB) * groups + at) * 64ul + rowIB];
        const uint mtGA = gm[(ulong(tileA) * units + (at >> 1u)) * 64ul + rowIA];
        const uint mtGB = gm[(ulong(tileB) * units + (at >> 1u)) * 64ul + rowIB];
        const uint mtUA = um[(ulong(tileA) * units + (at >> 1u)) * 64ul + rowIA];
        const uint mtUB = um[(ulong(tileB) * units + (at >> 1u)) * 64ul + rowIB];
        const float sGA = bf16_value(ushort(mtGA & 0xFFFFu));
        const float bGA = bf16_value(ushort(mtGA >> 16u));
        const float sGB = bf16_value(ushort(mtGB & 0xFFFFu));
        const float bGB = bf16_value(ushort(mtGB >> 16u));
        const float sUA = bf16_value(ushort(mtUA & 0xFFFFu));
        const float bUA = bf16_value(ushort(mtUA >> 16u));
        const float sUB = bf16_value(ushort(mtUB & 0xFFFFu));
        const float bUB = bf16_value(ushort(mtUB >> 16u));
#define TGO(C, A, SH) { \
            const float4 xv = x4[at * 8u + (C)]; \
            gA += dot(q4f_quad_pairs((wgA4.A), (SH)) * sGA + bGA, xv); \
            uA += dot(q4f_quad_pairs((wuA4.A), (SH)) * sUA + bUA, xv); \
            gB += dot(q4f_quad_pairs((wgB4.A), (SH)) * sGB + bGB, xv); \
            uB += dot(q4f_quad_pairs((wuB4.A), (SH)) * sUB + bUB, xv); }
        TGO(0u, x, 0u)
        TGO(1u, x, 1u)
        TGO(2u, y, 0u)
        TGO(3u, y, 1u)
        TGO(4u, z, 0u)
        TGO(5u, z, 1u)
        TGO(6u, w, 0u)
        TGO(7u, w, 1u)
#undef TGO
    }
    gA = simd_sum(gA);
    uA = simd_sum(uA);
    gB = simd_sum(gB);
    uB = simd_sum(uB);
    if (lane == 0u) {
        if (rowA < rows) {
            out[expert * inter + rowA] = (gA / (1.0f + exp(-gA))) * uA;
        }
        if (rowB < rows) {
            out[expert * inter + rowB] = (gB / (1.0f + exp(-gB))) * uB;
        }
    }
}

kernel void q4_moe_down_tiled(device const uint4 *plane [[buffer(0)]],
                              device const uint *meta [[buffer(1)]],
                              device const float *act [[buffer(2)]],
                              device const uint *chosen [[buffer(3)]],
                              device const float *wts [[buffer(4)]],
                              device float *out [[buffer(5)]],
                              device const uint *p [[buffer(6)]],
                              device const uint4 *sd_plane [[buffer(7)]],
                              device const uint *sd_meta [[buffer(8)]],
                              device const float *shared_scale [[buffer(9)]],
                              device float *hidden [[buffer(10)]],
                              device const float *inject [[buffer(11)]],
                              device const uint *slot_of [[buffer(12)]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint cols = p[1];
    const uint inter = p[3];
    const uint top_k = p[4];
    const uint hc = p[5];
    const uint experts = p[6];
    const uint side = lane >> 4u;
    const uint sub = lane & 15u;
    const uint halfwarp = sgid * 2u + side;
    const uint rowA = tgid * 16u + halfwarp * 2u;
    const uint rowB = rowA + 1u;
    const float4 inject4 = float4(inject[0], inject[1], inject[2], inject[3]);
    const uint groups = cols >> 5u;
    const uint units = cols >> 6u;
    const uint nblocks = groups;
    const uint atA_row = rowA < rows ? rowA : 0u;
    const uint atB_row = rowB < rows ? rowB : 0u;
    float accA = 0.0f;
    float accB = 0.0f;
    for (uint expert = 0u; expert <= top_k; ++expert) {
        const uint last = expert == top_k;
        const uint slot = last ? 0u : min(slot_of[chosen[expert]], experts - 1u);
        const uint baseA = last ? atA_row : slot * rows + atA_row;
        const uint baseB = last ? atB_row : slot * rows + atB_row;
        device const uint4 *wp = last ? sd_plane : plane;
        device const uint *mp = last ? sd_meta : meta;
        const uint tileA = baseA >> 6u;
        const uint rowIA = baseA & 63u;
        const uint tileB = baseB >> 6u;
        const uint rowIB = baseB & 63u;
        const device float *xv = act + expert * inter;
        const float weight = last ? shared_scale[0] : wts[expert];
        float dotA = 0.0f;
        float dotB = 0.0f;
        const uint at = sub;
        const uint4 wa = wp[(ulong(tileA) * groups + at) * 64ul + rowIA];
        const uint4 wb = wp[(ulong(tileB) * groups + at) * 64ul + rowIB];
        const uint mtA = mp[(ulong(tileA) * units + (at >> 1u)) * 64ul + rowIA];
        const uint mtB = mp[(ulong(tileB) * units + (at >> 1u)) * 64ul + rowIB];
        const float sa = bf16_value(ushort(mtA & 0xFFFFu));
        const float ba = bf16_value(ushort(mtA >> 16u));
        const float sb = bf16_value(ushort(mtB & 0xFFFFu));
        const float bb = bf16_value(ushort(mtB >> 16u));
        const device float4 *x4 = reinterpret_cast<const device float4 *>(xv + at * 32u);
#define TDOWN(C, WA, WB, SH) { \
            const float4 xx = x4[(C)]; \
            dotA += dot(q4f_quad_pairs((WA), (SH)) * sa + ba, xx); \
            dotB += dot(q4f_quad_pairs((WB), (SH)) * sb + bb, xx); }
        TDOWN(0u, wa.x, wb.x, 0u)
        TDOWN(1u, wa.x, wb.x, 1u)
        TDOWN(2u, wa.y, wb.y, 0u)
        TDOWN(3u, wa.y, wb.y, 1u)
        TDOWN(4u, wa.z, wb.z, 0u)
        TDOWN(5u, wa.z, wb.z, 1u)
        TDOWN(6u, wa.w, wb.w, 0u)
        TDOWN(7u, wa.w, wb.w, 1u)
#undef TDOWN
        accA += dotA * weight;
        accB += dotB * weight;
    }
    accA += simd_shuffle_xor(accA, 1u);
    accA += simd_shuffle_xor(accA, 2u);
    accA += simd_shuffle_xor(accA, 4u);
    accA += simd_shuffle_xor(accA, 8u);
    accB += simd_shuffle_xor(accB, 1u);
    accB += simd_shuffle_xor(accB, 2u);
    accB += simd_shuffle_xor(accB, 4u);
    accB += simd_shuffle_xor(accB, 8u);
    if (sub == 0u) {
        if (rowA < rows) {
            out[rowA] = accA;
            if (hc == 4u) {
                hidden[rowA] = hidden[rowA] + accA * inject4.x;
                hidden[rows + rowA] = hidden[rows + rowA] + accA * inject4.y;
                hidden[2u * rows + rowA] = hidden[2u * rows + rowA] + accA * inject4.z;
                hidden[3u * rows + rowA] = hidden[3u * rows + rowA] + accA * inject4.w;
            }
        }
        if (rowB < rows) {
            out[rowB] = accB;
            if (hc == 4u) {
                hidden[rowB] = hidden[rowB] + accB * inject4.x;
                hidden[rows + rowB] = hidden[rows + rowB] + accB * inject4.y;
                hidden[2u * rows + rowB] = hidden[2u * rows + rowB] + accB * inject4.z;
                hidden[3u * rows + rowB] = hidden[3u * rows + rowB] + accB * inject4.w;
            }
        }
    }
}
