// Fused RMSNorm over the concatenated Q and K rows.
//
// Q and K are normalized separately (different weight vectors) but the pass is
// identical, so one kernel covers both: rows `[0, q_rows)` read `q_in`, the rest
// read `k_in`. Both sides use the same `width` (one head's dimension).
#include <metal_stdlib>
using namespace metal;

constant uint kRowsPerThreadgroup = 4;

kernel void rmsnorm_qk(device const half *q_in [[buffer(0)]],
                       device const half *k_in [[buffer(1)]],
                       device const half *q_norm [[buffer(2)]],
                       device const half *k_norm [[buffer(3)]],
                       device half *q_out [[buffer(4)]],
                       device half *k_out [[buffer(5)]],
                       constant uint &width [[buffer(6)]],
                       constant uint &q_rows [[buffer(7)]],
                       constant uint &total_rows [[buffer(8)]],
                       constant float &eps [[buffer(9)]],
                       uint tgid [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint index = tgid * kRowsPerThreadgroup + sgid;
    if (index >= total_rows) {
        return;
    }

    const bool is_q = index < q_rows;
    device const half *src = is_q ? q_in + index * width : k_in + (index - q_rows) * width;
    device const half *norm = is_q ? q_norm : k_norm;
    device half *dst = is_q ? q_out + index * width : k_out + (index - q_rows) * width;

    float ss = 0.0f;
    for (uint i = lane; i < width; i += 32) {
        const float v = float(src[i]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / float(width) + eps);
    for (uint i = lane; i < width; i += 32) {
        dst[i] = half(float(src[i]) * inv * float(norm[i]));
    }
}
