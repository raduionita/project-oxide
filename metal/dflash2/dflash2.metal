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
