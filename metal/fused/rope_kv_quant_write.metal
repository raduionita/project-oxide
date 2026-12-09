// Fused RoPE + affine-4 KV quantization on write.
//
// A token's K (or V) vector is rotated and then written into the KV plane in the
// codec's byte layout, so the rotated fp32 vector never exists in memory and the
// attention path never sees an unrotated or f32 copy. One simdgroup owns one
// head; the whole head is one quantization group, which is what the host
// `AffineKv` codec uses for its scale/bias pair.
//
// `rope = 0` skips the rotation, so V reuses this kernel unchanged.
#include <metal_stdlib>
using namespace metal;

kernel void rope_kv_quant_write(device const half *values [[buffer(0)]],
                                device uint *packed [[buffer(1)]],
                                device half *scales [[buffer(2)]],
                                device half *biases [[buffer(3)]],
                                constant uint &head_dim [[buffer(4)]],
                                constant uint &position [[buffer(5)]],
                                constant float &theta [[buffer(6)]],
                                constant uint &rope [[buffer(7)]],
                                uint head [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tile[1024];
    threadgroup atomic_uint words[128];

    device const half *src = values + head * head_dim;

    if (rope != 0) {
        const uint half_dim = head_dim >> 1;
        for (uint i = lane; i < half_dim; i += 32) {
            const float exponent = 2.0f * float(i) / float(head_dim);
            const float angle = float(position) / powr(theta, exponent);
            const float c = cos(angle);
            const float s = sin(angle);
            const float a = float(src[i]);
            const float b = float(src[i + half_dim]);
            tile[i] = a * c - b * s;
            tile[i + half_dim] = b * c + a * s;
        }
    } else {
        for (uint i = lane; i < head_dim; i += 32) {
            tile[i] = float(src[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lo = INFINITY;
    float hi = -INFINITY;
    for (uint i = lane; i < head_dim; i += 32) {
        lo = min(lo, tile[i]);
        hi = max(hi, tile[i]);
    }
    lo = simd_min(lo);
    hi = simd_max(hi);
    const float scale = (hi - lo) / 15.0f;
    const float bias = lo;

    const uint count = (head_dim + 7) >> 3;
    for (uint w = lane; w < count; w += 32) {
        atomic_store_explicit(&words[w], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane; i < head_dim; i += 32) {
        const float q = scale > 0.0f ? clamp(round((tile[i] - bias) / scale), 0.0f, 15.0f) : 0.0f;
        const uint code = uint(q);
        const uint word = i >> 3;
        const uint shift = (i & 7) * 4;
        atomic_fetch_or_explicit(&words[word], code << shift, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint w = lane; w < count; w += 32) {
        packed[head * count + w] = atomic_load_explicit(&words[w], memory_order_relaxed);
    }
    if (lane == 0) {
        scales[head] = half(scale);
        biases[head] = half(bias);
    }
}
