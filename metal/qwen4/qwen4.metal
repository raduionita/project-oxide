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
                      device const half *srow,
                      device const half *brow,
                      device const float *x,
                      uint at,
                      uint words_per_group) {
    const uint4 block = wrow[at];
    const uint g = (at << 2) / words_per_group;
    const float scale = float(srow[g]);
    const float bias = float(brow[g]);
    const uint base = at << 5;
    // Four neighbours are one aligned float4, so a word costs two loads.
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float acc = 0.0f;
    #pragma unroll
    for (uint b = 0; b < 4; ++b) {
        const uint word = block[b];
        #pragma unroll
        for (uint j = 0; j < 8; j += 4) {
            const float4 wv = float4(float((word >> (4 * j)) & 0xFu),
                                     float((word >> (4 * j + 4)) & 0xFu),
                                     float((word >> (4 * j + 8)) & 0xFu),
                                     float((word >> (4 * j + 12)) & 0xFu)) *
                              scale + float4(bias);
            acc += dot(wv, x4[(base + (b << 3) + j) >> 2]);
        }
    }
    return acc;
}

// Every 4-bit block of one row against the half input, summed per lane.
inline float q4_span(device const uint4 *wrow,
                    device const half *srow,
                    device const half *brow,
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
                    device const half *srow,
                    device const half *brow,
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
                          device const half *scales [[buffer(1)]],
                          device const half *biases [[buffer(2)]],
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
        device const half *srow = scales + row * groups;
        device const half *brow = biases + row * groups;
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
                            device const half *scales [[buffer(1)]],
                            device const half *biases [[buffer(2)]],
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
    device const half *srow = scales + row * groups;
    device const half *brow = biases + row * groups;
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

// Same delta rule, but the state rows stay in registers for the whole chunk.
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
                           device const float *keys [[buffer(2)]],
                           device const float *values [[buffer(3)]],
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
        device const float *row = keys + position * kv_dim + kv_head * head_dim + lane * wide;
        float dot = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            dot += query[i] * row[i];
        }
        const float score = simd_sum(dot) * scale;
        const float next_max = max(running_max, score);
        const float correction = exp(running_max - next_max);
        const float weight = exp(score - next_max);
        running_sum = running_sum * correction + weight;
        running_max = next_max;
        device const float *vr = values + position * kv_dim + kv_head * head_dim + lane * wide;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            acc[i] = acc[i] * correction + weight * vr[i];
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
kernel void q4_moe_gateup_act(device const uint *gate_packed [[buffer(0)]],
                              device const half *gate_scales [[buffer(1)]],
                              device const half *gate_biases [[buffer(2)]],
                              device const uint *up_packed [[buffer(3)]],
                              device const half *up_scales [[buffer(4)]],
                              device const half *up_biases [[buffer(5)]],
                              device const float *x [[buffer(6)]],
                              device float *out [[buffer(7)]],
                              device const uint *p [[buffer(8)]],
                              device uint *chosen [[buffer(9)]],
                              device const uint *shared_gate_packed [[buffer(10)]],
                              device const half *shared_gate_scales [[buffer(11)]],
                              device const half *shared_gate_biases [[buffer(12)]],
                              device const uint *shared_up_packed [[buffer(13)]],
                              device const half *shared_up_scales [[buffer(14)]],
                              device const half *shared_up_biases [[buffer(15)]],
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
    const uint blocks = rows / 4u;
    const uint expert = tgid / blocks;
    // Picking eight of 256 logits is cheap, so each threadgroup redoes it.
    threadgroup uint chosen_tg[8];
    threadgroup float wts_tg[8];
    threadgroup float scale_tg[1];
    if (sgid == 0u) {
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
                chosen_tg[round] = ids[round];
                total += exp(vals[round] - vals[0]);
            }
            for (uint round = 0u; round < top_k; ++round) {
                wts_tg[round] = exp(vals[round] - vals[0]) / total;
            }
            scale_tg[0] = 1.0f / (1.0f + exp(-shared_logit[0]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The first threadgroup hands the pick to the down projection that follows.
    if (tgid == 0u && sgid == 0u && lane == 0u) {
        for (uint round = 0u; round < top_k; ++round) {
            chosen[round] = chosen_tg[round];
            wts[round] = wts_tg[round];
        }
        shared_scale[0] = scale_tg[0];
    }
    if (expert > top_k) {
        return;
    }
    const uint row = (tgid % blocks) * 4u + sgid;
    if (row >= rows) {
        return;
    }
    // The shared expert rides the same grid as the last segment.
    const uint last = expert == top_k;
    // Resident experts map to themselves; a streamed arm points at its arena slot.
    const uint slot = last ? 0u : min(slot_of[chosen_tg[expert]], experts - 1u);
    const uint base = last ? 0u : slot * inter;
    device const uint *gp = last ? shared_gate_packed : gate_packed;
    device const half *gs = last ? shared_gate_scales : gate_scales;
    device const half *gb = last ? shared_gate_biases : gate_biases;
    device const uint *up = last ? shared_up_packed : up_packed;
    device const half *us = last ? shared_up_scales : up_scales;
    device const half *ub = last ? shared_up_biases : up_biases;
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint words_per_group = group >> 3;
    const uint nblocks = words >> 2;
    const uint at = base + row;
    // Both halves of the expert read the same input, so one pass covers both.
    const float gate = simd_sum(q4_row(
        reinterpret_cast<device const uint4 *>(gp + at * words),
        gs + at * groups,
        gb + at * groups,
        x,
        lane,
        nblocks,
        words_per_group));
    const float up_value = simd_sum(q4_row(
        reinterpret_cast<device const uint4 *>(up + at * words),
        us + at * groups,
        ub + at * groups,
        x,
        lane,
        nblocks,
        words_per_group));
    if (lane == 0u) {
        out[expert * inter + row] = (gate / (1.0f + exp(-gate))) * up_value;
    }
}

kernel void q4_moe_down(device const uint *packed [[buffer(0)]],
                        device const half *scales [[buffer(1)]],
                        device const half *biases [[buffer(2)]],
                        device const float *act [[buffer(3)]],
                        device const uint *chosen [[buffer(4)]],
                        device const float *wts [[buffer(5)]],
                        device float *out [[buffer(6)]],
                        device const uint *p [[buffer(7)]],
                        device const uint *shared_packed [[buffer(8)]],
                        device const half *shared_scales [[buffer(9)]],
                        device const half *shared_biases [[buffer(10)]],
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
    // The down row is 512 wide, so half a warp covers it; two rows share one warp.
    const uint side = lane >> 4u;
    const uint sub = lane & 15u;
    const uint row = tgid * 8u + sgid * 2u + side;
    // Inject weights are read up front, they are the same for every row.
    const float4 inject4 = float4(inject[0], inject[1], inject[2], inject[3]);
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint words_per_group = group >> 3;
    const uint nblocks = words >> 2;
    // Rows past the end clamp to the first row and skip the store.
    const uint valid = row < rows;
    const uint at_row = valid ? row : 0u;
    float acc = 0.0f;
    // The shared expert is the last segment, so the sum closes in one place.
    for (uint expert = 0; expert <= top_k; ++expert) {
        const uint last = expert == top_k;
        // The slot table is identity for resident shards and arena-based when streamed.
        const uint slot = last ? 0u : min(slot_of[chosen[expert]], experts - 1u);
        const uint base_row = last ? at_row : slot * rows + at_row;
        device const uint4 *wrow = reinterpret_cast<device const uint4 *>(
            (last ? shared_packed : packed) + base_row * words);
        device const half *srow = (last ? shared_scales : scales) + base_row * groups;
        device const half *brow = (last ? shared_biases : biases) + base_row * groups;
        const device float *xv = act + expert * inter;
        const float weight = last ? shared_scale[0] : wts[expert];
        // Keep the per-lane partial open so the nine expert loads overlap.
        acc += q4_span(wrow, srow, brow, xv, sub, 16u, nblocks, words_per_group) * weight;
    }
    // Sixteen lanes hold one row, so four shuffles close the sum per half.
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 8u);
    if (sub == 0u && valid) {
        out[row] = acc;
        // The routed sum is complete here, so the residual add rides along for free.
        if (hc == 4u) {
            hidden[row] = hidden[row] + acc * inject4.x;
            hidden[rows + row] = hidden[rows + row] + acc * inject4.y;
            hidden[2u * rows + row] = hidden[2u * rows + row] + acc * inject4.z;
            hidden[3u * rows + row] = hidden[3u * rows + row] + acc * inject4.w;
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
kernel void q4_gemv(device const uint *packed [[buffer(0)]],
                    device const half *scales [[buffer(1)]],
                    device const half *biases [[buffer(2)]],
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
    const uint words_per_group = group >> 3;
    const uint nblocks = words >> 2;
    // One threadgroup owns 16 rows, so the shared x is fetched once for all of them.
    const uint first = tgid * 16u + sgid;
    // Four rows in flight per lane, so the reduction does not serialize the loads.
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint offset = 0u; offset < 16u; offset += 4u) {
        const uint row = first + offset;
        if (row >= rows) {
            continue;
        }
        device const uint4 *wrow = reinterpret_cast<device const uint4 *>(packed + row * words);
        device const half *srow = scales + row * groups;
        device const half *brow = biases + row * groups;
        acc[offset >> 2] = q4_row(wrow, srow, brow, x, lane, nblocks, words_per_group);
    }
    for (uint part = 0u; part < 4u; ++part) {
        const uint row = first + part * 4u;
        if (row >= rows) {
            continue;
        }
        const float total = simd_sum(acc[part]);
        if (lane == 0u) {
            y[row] = total;
        }
    }
}

// Router GEMV: the expert matrix stays in f32, so no unpacking. One extra
// threadgroup scores the shared expert's single 4-bit gate row.
kernel void q4_router_gemv(device const float *w [[buffer(0)]],
                           device const float *x [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           device const uint *p [[buffer(3)]],
                           device const uint *scalar_packed [[buffer(4)]],
                           device const half *scalar_scales [[buffer(5)]],
                           device const half *scalar_biases [[buffer(6)]],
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
                          device const half *scales0 [[buffer(6)]],
                          device const half *scales1 [[buffer(7)]],
                          device const half *scales2 [[buffer(8)]],
                          device const half *scales3 [[buffer(9)]],
                          device const half *scales4 [[buffer(10)]],
                          device const half *scales5 [[buffer(11)]],
                          device const half *biases0 [[buffer(12)]],
                          device const half *biases1 [[buffer(13)]],
                          device const half *biases2 [[buffer(14)]],
                          device const half *biases3 [[buffer(15)]],
                          device const half *biases4 [[buffer(16)]],
                          device const half *biases5 [[buffer(17)]],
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
    device const half *scales;
    device const half *biases;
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
    const uint words_per_group = group >> 3;
    const uint nblocks = words >> 2;
    const uint row = block * 8u + sgid;
    if (row >= segp[0]) {
        return;
    }
    device const uint4 *wrow =
        reinterpret_cast<device const uint4 *>(packed + segp[1] + row * words);
    device const half *srow = scales + segp[2] + row * groups;
    device const half *brow = biases + segp[3] + row * groups;
    const float acc = simd_sum(q4_row(wrow, srow, brow, x, lane, nblocks, words_per_group));
    if (lane == 0u) {
        out[segp[4] + row] = acc;
    }
}

// Q head and KV head normalisation in one dispatch; the branch is per group.
kernel void q4_attn_qkv(device const float *q [[buffer(0)]],
                        device const float *qw [[buffer(1)]],
                        device float *qn [[buffer(2)]],
                        device const float *k [[buffer(3)]],
                        device const float *v [[buffer(4)]],
                        device const float *kw [[buffer(5)]],
                        device float *keys [[buffer(6)]],
                        device float *values [[buffer(7)]],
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
    device float *kdst = keys + position * kv_dim + head * head_dim;
    float sum = 0.0f;
    for (uint index = tid; index < head_dim; index += lsize) {
        sum += ksrc[index] * ksrc[index];
    }
    const float scale = (rsqrt(group_sum(sum, shared, tid, lsize) / float(head_dim) + 1e-6f));
    for (uint index = tid; index < head_dim; index += lsize) {
        kdst[index] = ksrc[index] * scale * kw[index];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < half_dim) {
        const float inv = powr(theta, float(2 * tid) / float(rotary));
        const float angle = float(position) / inv;
        const float sine = sin(angle);
        const float cosine = cos(angle);
        const float first = kdst[tid];
        const float second = kdst[tid + half_dim];
        kdst[tid] = first * cosine - second * sine;
        kdst[tid + half_dim] = second * cosine + first * sine;
    }
    for (uint index = tid; index < head_dim; index += lsize) {
        values[position * kv_dim + head * head_dim + index] = v[head * head_dim + index];
    }
}
