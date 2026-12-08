// DFlash2 draft kernels: a small 8-row block draft over a quantized backbone.
//
// Everything here works on a whole block at once. Rows are block positions, so
// a batch of 8 is the natural unit and the weights are read once per block.
#include <metal_stdlib>
using namespace metal;

// Copies a flat run of floats, used to lift the target's attention taps.
kernel void dflash2_copy(device const float *src [[buffer(0)]],
                         device float *dst [[buffer(1)]],
                         constant uint &count [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < count) {
        dst[gid] = src[gid];
    }
}

// Batched RMS norm with one shared weight and an optional residual add.
//
// One threadgroup per row; `p` is [width, eps bits, do_add]. With `do_add` the
// sum lives on and is written back to `res_out`, otherwise the row is copied.
kernel void dflash2_rmsnorm(device const float *x [[buffer(0)]],
                            device const float *residual [[buffer(1)]],
                            device const float *w [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            device float *res_out [[buffer(4)]],
                            constant uint *p [[buffer(5)]],
                            uint tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lsize [[threads_per_threadgroup]]) {
    const uint width = p[0];
    const float eps = as_type<float>(p[1]);
    const bool do_add = p[2] != 0;
    device const float *src = x + tgid * width;
    device float *sum_out = res_out + tgid * width;
    threadgroup float shared[8];

    // First pass: form the residual sum and its mean square.
    float acc = 0.0f;
    for (uint i = tid; i < width; i += lsize) {
        const float v = do_add ? src[i] + residual[tgid * width + i] : src[i];
        sum_out[i] = do_add ? v : src[i];
        acc += v * v;
    }
    acc = simd_sum(acc);
    if ((tid & 31u) == 0u) {
        shared[tid >> 5] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0; i < lsize / 32u; ++i) {
            total += shared[i];
        }
        shared[0] = rsqrt(total / float(width) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = shared[0];

    // Second pass: apply the weight. The sum is read back, so an in-place residual stays correct.
    for (uint i = tid; i < width; i += lsize) {
        const float v = do_add ? sum_out[i] : src[i];
        out[tgid * width + i] = w[i] * v * scale;
    }
}

// Per-head RMS norm plus neox RoPE at the row's absolute position.
//
// One threadgroup of 32 lanes per (row, head) at head_dim 128, four dims per
// lane. `p` is [rows, heads, head_dim, rotary, theta bits, eps bits].
kernel void dflash2_norm_rope(device const float *x [[buffer(0)]],
                              device const float *w [[buffer(1)]],
                              device const uint *positions [[buffer(2)]],
                              device float *out [[buffer(3)]],
                              constant uint *p [[buffer(4)]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint heads = p[1];
    const uint head_dim = p[2];
    const uint rotary = p[3];
    const float theta = as_type<float>(p[4]);
    const float eps = as_type<float>(p[5]);
    if (tgid >= rows * heads) {
        return;
    }
    const uint row = tgid / heads;
    device const float *src = x + tgid * head_dim;
    device float *dst = out + tgid * head_dim;

    // Sum of squares over the head, then the weighted copy.
    float acc = 0.0f;
    for (uint j = 0; j < 4u; ++j) {
        const float v = src[lane * 4u + j];
        acc += v * v;
    }
    acc = simd_sum(acc);
    const float scale = rsqrt(acc / float(head_dim) + eps);
    for (uint j = 0; j < 4u; ++j) {
        const uint i = lane * 4u + j;
        dst[i] = w[i] * src[i] * scale;
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Both halves of a pair must be written before the rotation reads them.
    const uint pairs = rotary >> 1;
    for (uint i = lane; i < pairs; i += 32u) {
        const float angle = float(positions[row]) * pow(theta, -2.0f * float(i) / float(rotary));
        const float c = cos(angle);
        const float s = sin(angle);
        const float a = dst[i];
        const float b = dst[i + pairs];
        dst[i] = a * c - b * s;
        dst[i + pairs] = b * c + a * s;
    }
}

// Writes one row of K/V into the ring slot for its absolute position.
//
// `p` is [rows, kv_heads, head_dim, ring]; `k` is already normed and rotated.
kernel void dflash2_kv_write(device const float *k_in [[buffer(0)]],
                             device const float *v_in [[buffer(1)]],
                             device float *keys [[buffer(2)]],
                             device float *values [[buffer(3)]],
                             device const uint *positions [[buffer(4)]],
                             constant uint *p [[buffer(5)]],
                             uint gid [[thread_position_in_grid]]) {
    const uint rows = p[0];
    const uint kv_heads = p[1];
    const uint head_dim = p[2];
    const uint ring = p[3];
    const uint width = kv_heads * head_dim;
    if (gid >= rows * width) {
        return;
    }
    const uint row = gid / width;
    const uint ch = gid % width;
    const uint pos = positions[row];
    const uint slot = pos % ring;
    keys[slot * width + ch] = k_in[gid];
    values[slot * width + ch] = v_in[gid];
}

// Dynamic grouped convolution, block local, `taps` taps per side.
//
// `hidden` is the sublayer input (side 0) or output (side 1); `delta` holds the
// per-row coefficients `[rows, 2, taps, groups]`. `p` is [rows, width, taps,
// groups, group_size, block_size, side, block_start].
kernel void dflash2_conv(device const float *hidden [[buffer(0)]],
                         device const float *base [[buffer(1)]],
                         device const float *delta [[buffer(2)]],
                         device float *out [[buffer(3)]],
                         constant uint *p [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    const uint rows = p[0];
    const uint width = p[1];
    const uint taps = p[2];
    const uint groups = p[3];
    const uint group_size = p[4];
    const uint block_size = p[5];
    const uint side = p[6];
    const uint block_start = p[7];
    if (gid >= rows * width) {
        return;
    }
    const uint row = gid / width;
    const uint ch = gid % width;
    const uint local = row % block_size;
    const uint group = ch / group_size;

    // Tap 0 is the identity tap; later taps read the previous block row.
    float acc = 0.0f;
    for (uint tap = 0; tap < taps; ++tap) {
        if (local >= tap) {
            const uint at = ((row * 2u + side) * taps + tap) * groups + group;
            const float coeff = base[(side * taps + tap) * width + ch] + delta[at];
            acc += coeff * hidden[(row - tap) * width + ch];
        }
    }
    out[gid] = acc;
}

// GQA attention over the draft ring plus the in-block causal prefix.
//
// One threadgroup of 32 lanes per (row, head) at head_dim 128, four dims per
// lane. Keys newer than the row's own position are never read, so later block
// rows stay hidden. `p` is [rows, heads, kv_heads, head_dim, ring, window].
kernel void dflash2_attn(device const float *q [[buffer(0)]],
                         device const float *keys [[buffer(1)]],
                         device const float *values [[buffer(2)]],
                         device const uint *positions [[buffer(3)]],
                         device float *out [[buffer(4)]],
                         constant uint *p [[buffer(5)]],
                         uint tgid [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint heads = p[1];
    const uint kv_heads = p[2];
    const uint head_dim = p[3];
    const uint ring = p[4];
    const uint window = p[5];
    if (tgid >= rows * heads) {
        return;
    }
    const uint row = tgid / heads;
    const uint head = tgid % heads;
    const uint group = heads / kv_heads;
    const uint kv_head = head / group;
    const uint pos = positions[row];
    const float scale = rsqrt(float(head_dim));

    // The query half of this lane.
    device const float *qrow = q + (row * heads + head) * head_dim + lane * 4u;
    float qv[4];
    for (uint j = 0; j < 4u; ++j) {
        qv[j] = qrow[j];
    }

    // Online softmax so one pass over the ring is enough.
    float running_max = -1e30f;
    float running_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint span = min(pos + 1u, window);
    for (uint step = 0; step < span; ++step) {
        const uint at = pos - step;
        const uint slot = at % ring;
        device const float *krow =
            keys + (slot * kv_heads + kv_head) * head_dim + lane * 4u;
        float dot = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            dot += qv[j] * krow[j];
        }
        const float score = simd_sum(dot) * scale;
        const float next = max(running_max, score);
        const float keep = exp(running_max - next);
        const float pick = exp(score - next);
        running_sum = running_sum * keep + pick;
        running_max = next;
        device const float *vrow =
            values + (slot * kv_heads + kv_head) * head_dim + lane * 4u;
        for (uint j = 0; j < 4u; ++j) {
            acc[j] = acc[j] * keep + pick * vrow[j];
        }
    }
    device float *dst = out + (row * heads + head) * head_dim + lane * 4u;
    const float norm = 1.0f / running_sum;
    for (uint j = 0; j < 4u; ++j) {
        dst[j] = acc[j] * norm;
    }
}

// SwiGLU with an f32 output, because the draft down projection reads f32.
kernel void dflash2_swiglu(device const float *gate [[buffer(0)]],
                           device const float *up [[buffer(1)]],
                           device float *out [[buffer(2)]],
                           constant uint &count [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid < count) {
        const float g = gate[gid];
        out[gid] = (g / (1.0f + exp(-g))) * up[gid];
    }
}


// Top-K vocabulary logits per row: shards of 256 threads each select their
// shard's top K by value descending, id ascending.
kernel void dflash2_select_top16(device const float *logits [[buffer(0)]],
                                 device uint *ids [[buffer(1)]],
                                 device float *vals [[buffer(2)]],
                                 constant uint *p [[buffer(3)]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint columns = p[1];
    const uint shards = p[2];
    const uint top = p[3];
    const uint leading = p[4];
    const uint trailing = p[5];
    const uint row = tgid / shards;
    const uint shard = tgid - row * shards;
    if (row >= rows) return;
    const uint begin = (ulong(columns) * shard) / shards;
    const uint end = (ulong(columns) * (shard + 1u)) / shards;
    device const float *src = logits + ulong(row) * columns;
    float lv[16];
    uint li[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        lv[i] = -INFINITY;
        li[i] = 0xFFFFFFFFu;
    }
    const auto better = [](float av, uint ai, float bv, uint bi) {
        return av > bv || (av == bv && ai < bi);
    };
    for (uint i = begin + tid; i < end; i += 256u) {
        const float v = src[i];
        if (!isfinite(v)) continue;
        if (better(v, i, lv[15], li[15])) {
            float vc = v;
            uint ic = i;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                if (better(vc, ic, lv[k], li[k])) {
                    const float ov = lv[k];
                    const uint oi = li[k];
                    lv[k] = vc;
                    li[k] = ic;
                    vc = ov;
                    ic = oi;
                }
            }
        }
    }
    threadgroup float warp_v[8];
    threadgroup uint warp_i[8];
    threadgroup float chosen_v;
    threadgroup uint chosen_i;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    for (uint pass = 0u; pass < top; ++pass) {
        float best = lv[0];
        uint best_i = li[0];
        #pragma unroll
        for (uint step = 16u; step >= 1u; step >>= 1u) {
            const float ov = simd_shuffle_xor(best, step);
            const uint oi = simd_shuffle_xor(best_i, step);
            if (better(ov, oi, best, best_i)) {
                best = ov;
                best_i = oi;
            }
            if (step == 1u) break;
        }
        if (lane == 0u) {
            warp_v[warp] = best;
            warp_i[warp] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tv = warp_v[0];
            uint ti = warp_i[0];
            for (uint w = 1u; w < 8u; ++w) {
                const float ov = warp_v[w];
                const uint oi = warp_i[w];
                if (better(ov, oi, tv, ti)) {
                    tv = ov;
                    ti = oi;
                }
            }
            chosen_v = tv;
            chosen_i = ti;
            const uint out = (row * shards + shard) * top + pass;
            ids[out] = ti < leading ? ti : ti - leading + trailing;
            vals[out] = tv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lv[0] == chosen_v && li[0] == chosen_i) {
            #pragma unroll
            for (uint k = 0u; k < 15u; ++k) {
                lv[k] = lv[k + 1u];
                li[k] = li[k + 1u];
            }
            lv[15] = -INFINITY;
            li[15] = 0xFFFFFFFFu;
        }
    }
}

// Split-key draft attention: two warps take four query heads each of one KV
// head for one row and one key chunk, reading each key and value once.
kernel void dflash2_attn_split(device const float *q [[buffer(0)]],
                               device const float *keys [[buffer(1)]],
                               device const float *values [[buffer(2)]],
                               device const uint *positions [[buffer(3)]],
                               device float *partial_out [[buffer(4)]],
                               device float *partial_stats [[buffer(5)]],
                               constant uint *p [[buffer(6)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint heads = p[1];
    const uint kv_heads = p[2];
    const uint dim = p[3];
    const uint ring = p[4];
    const uint window = p[5];
    const uint chunks = p[6];
    const uint per = p[7];
    const uint chunk = tg.x;
    const uint row = tg.y;
    const uint kv_head = tg.z;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint per_head = heads / kv_heads;
    if (row >= rows || kv_head >= kv_heads || chunk >= chunks || per_head != 8u || warp >= 2u) {
        return;
    }
    const uint head0 = kv_head * per_head + warp * 4u;
    const uint pos = positions[row];
    const uint hi = positions[rows - 1u];
    const float scale = rsqrt(float(dim));
    const uint kv_width = kv_heads * dim;
    float4 qv[4];
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
        qv[h] = reinterpret_cast<device const float4 *>(
            q + (row * heads + head0 + h) * dim)[lane];
    }
    float running_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float running_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 acc[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    const uint base = chunk * per;
    for (uint k = 0u; k < per; ++k) {
        const int signed_p = int(hi) - int(base + k);
        if (signed_p < 0) {
            break;
        }
        const uint p0 = uint(signed_p);
        if (p0 > pos || pos - p0 >= window) {
            continue;
        }
        const uint slot = p0 % ring;
        const float4 kv = reinterpret_cast<device const float4 *>(
            keys + (slot * kv_width + kv_head * dim))[lane];
        const float4 vv = reinterpret_cast<device const float4 *>(
            values + (slot * kv_width + kv_head * dim))[lane];
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            const float dot = qv[h].x * kv.x + qv[h].y * kv.y +
                              qv[h].z * kv.z + qv[h].w * kv.w;
            const float score = simd_sum(dot) * scale;
            const float next = max(running_max[h], score);
            const float keep = exp(running_max[h] - next);
            const float pick = exp(score - next);
            running_sum[h] = running_sum[h] * keep + pick;
            running_max[h] = next;
            acc[h] = float4(acc[h].x * keep + pick * vv.x,
                            acc[h].y * keep + pick * vv.y,
                            acc[h].z * keep + pick * vv.z,
                            acc[h].w * keep + pick * vv.w);
        }
    }
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
        const uint head = head0 + h;
        const uint at = ((chunk * rows + row) * heads + head) * dim + lane * 4u;
        partial_out[at] = acc[h].x;
        partial_out[at + 1u] = acc[h].y;
        partial_out[at + 2u] = acc[h].z;
        partial_out[at + 3u] = acc[h].w;
        if (lane == 0u) {
            const uint st = ((chunk * rows + row) * heads + head) * 2u;
            partial_stats[st] = running_sum[h] > 0.0f ? running_max[h] : -INFINITY;
            partial_stats[st + 1u] = running_sum[h];
        }
    }
}

// Combines draft attention key-chunk partials and normalizes the output.
kernel void dflash2_attn_merge(device const float *partial_out [[buffer(0)]],
                               device const float *partial_stats [[buffer(1)]],
                               device float *out [[buffer(2)]],
                               constant uint *p [[buffer(3)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint heads = p[1];
    const uint dim = p[2];
    const uint chunks = p[3];
    const uint row = tg / heads;
    const uint head = tg - row * heads;
    const uint lane = tid;
    if (row >= rows || head >= heads || lane >= 32u) {
        return;
    }
    float top = -INFINITY;
    for (uint c = 0u; c < chunks; ++c) {
        const uint st = ((c * rows + row) * heads + head) * 2u;
        const float sum = partial_stats[st + 1u];
        if (sum > 0.0f) {
            top = max(top, partial_stats[st]);
        }
    }
    float total = 0.0f;
    float4 acc = float4(0.0f);
    for (uint c = 0u; c < chunks; ++c) {
        const uint st = ((c * rows + row) * heads + head) * 2u;
        const float sum = partial_stats[st + 1u];
        if (sum > 0.0f) {
            const float weight = exp(partial_stats[st] - top);
            total += weight * sum;
            const uint at = ((c * rows + row) * heads + head) * dim + lane * 4u;
            const float4 part = float4(partial_out[at], partial_out[at + 1u],
                                       partial_out[at + 2u], partial_out[at + 3u]);
            acc = float4(acc.x + weight * part.x, acc.y + weight * part.y,
                         acc.z + weight * part.z, acc.w + weight * part.w);
        }
    }
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;
    const uint at = (row * heads + head) * dim + lane * 4u;
    out[at] = acc.x * inv;
    out[at + 1u] = acc.y * inv;
    out[at + 2u] = acc.z * inv;
    out[at + 3u] = acc.w * inv;
}

// Draft query normalization and RoPE, key normalization and RoPE into the ring,
// and the value copy into the ring in one dispatch.
// p = [rows, heads, kv_heads, head_dim, rotary, theta bits, eps bits, ring]
kernel void dflash2_qkv_finish(device const float *q [[buffer(0)]],
                               device const float *qw [[buffer(1)]],
                               device float *qn [[buffer(2)]],
                               device const float *k [[buffer(3)]],
                               device const float *kw [[buffer(4)]],
                               device const float *v [[buffer(5)]],
                               device float *keys [[buffer(6)]],
                               device float *values [[buffer(7)]],
                               device const uint *positions [[buffer(8)]],
                               constant uint *p [[buffer(9)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint heads = p[1];
    const uint kv_heads = p[2];
    const uint head_dim = p[3];
    const uint rotary = p[4];
    const float theta = as_type<float>(p[5]);
    const float eps = as_type<float>(p[6]);
    const uint ring = p[7];
    const uint slots = heads + kv_heads;
    const uint row = tgid / slots;
    const uint slot = tgid - row * slots;
    if (row >= rows) {
        return;
    }
    const uint lane = tid;
    const uint kv_width = kv_heads * head_dim;
    if (slot >= heads) {
        const uint head = slot - heads;
        const uint ring_slot = positions[row] % ring;
        device float *vdst = values + ring_slot * kv_width + head * head_dim + lane * 4u;
        device const float *vsrc = v + row * kv_width + head * head_dim + lane * 4u;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            vdst[j] = vsrc[j];
        }
        threadgroup float tmp_k[128];
        device const float *src = k + row * kv_width + head * head_dim;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float value = src[lane * 4u + j];
            acc += value * value;
        }
        acc = simd_sum(acc);
        const float scale = rsqrt(acc / float(head_dim) + eps);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint i = lane * 4u + j;
            tmp_k[i] = kw[i] * src[i] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pairs = rotary >> 1u;
        device float *kdst = keys + ring_slot * kv_width + head * head_dim;
        for (uint i = lane; i < pairs; i += 32u) {
            const float angle = float(positions[row]) * pow(theta, -2.0f * float(i) / float(rotary));
            const float c = cos(angle);
            const float s = sin(angle);
            const float a = tmp_k[i];
            const float b = tmp_k[i + pairs];
            kdst[i] = a * c - b * s;
            kdst[i + pairs] = b * c + a * s;
        }
        return;
    }
    threadgroup float tmp_q[128];
    const uint head = slot;
    const uint width = heads * head_dim;
    device const float *src = q + (row * heads + head) * head_dim;
    float acc = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float value = src[lane * 4u + j];
        acc += value * value;
    }
    acc = simd_sum(acc);
    const float scale = rsqrt(acc / float(head_dim) + eps);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint i = lane * 4u + j;
        tmp_q[i] = qw[i] * src[i] * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pairs = rotary >> 1u;
    device float *dst = qn + row * width + head * head_dim;
    for (uint i = lane; i < pairs; i += 32u) {
        const float angle = float(positions[row]) * pow(theta, -2.0f * float(i) / float(rotary));
        const float c = cos(angle);
        const float s = sin(angle);
        const float a = tmp_q[i];
        const float b = tmp_q[i + pairs];
        dst[i] = a * c - b * s;
        dst[i + pairs] = b * c + a * s;
    }
}

// Draft key norm and RoPE into the ring, plus the value ring copy, for context rows.
// p = [rows, kv_heads, head_dim, rotary, theta bits, eps bits, ring]
kernel void dflash2_kv_finish(device const float *k [[buffer(0)]],
                              device const float *kw [[buffer(1)]],
                              device const float *v [[buffer(2)]],
                              device float *keys [[buffer(3)]],
                              device float *values [[buffer(4)]],
                              device const uint *positions [[buffer(5)]],
                              constant uint *p [[buffer(6)]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint kv_heads = p[1];
    const uint head_dim = p[2];
    const uint rotary = p[3];
    const float theta = as_type<float>(p[4]);
    const float eps = as_type<float>(p[5]);
    const uint ring = p[6];
    const uint row = tgid / kv_heads;
    const uint head = tgid - row * kv_heads;
    if (row >= rows) {
        return;
    }
    const uint lane = tid;
    const uint kv_width = kv_heads * head_dim;
    const uint ring_slot = positions[row] % ring;
    device float *vdst = values + ring_slot * kv_width + head * head_dim + lane * 4u;
    device const float *vsrc = v + row * kv_width + head * head_dim + lane * 4u;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        vdst[j] = vsrc[j];
    }
    threadgroup float tmp[128];
    device const float *src = k + row * kv_width + head * head_dim;
    float acc = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float value = src[lane * 4u + j];
        acc += value * value;
    }
    acc = simd_sum(acc);
    const float scale = rsqrt(acc / float(head_dim) + eps);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint i = lane * 4u + j;
        tmp[i] = kw[i] * src[i] * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pairs = rotary >> 1u;
    device float *kdst = keys + ring_slot * kv_width + head * head_dim;
    for (uint i = lane; i < pairs; i += 32u) {
        const float angle = float(positions[row]) * pow(theta, -2.0f * float(i) / float(rotary));
        const float c = cos(angle);
        const float s = sin(angle);
        const float a = tmp[i];
        const float b = tmp[i + pairs];
        kdst[i] = a * c - b * s;
        kdst[i + pairs] = b * c + a * s;
    }
}
