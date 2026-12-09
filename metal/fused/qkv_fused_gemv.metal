// Fused Q/K/V projections from one activation read.
//
// Three separate GEMVs read `x` three times and launch three grids. In decode
// `x` is small relative to the weights, so the win here is one kernel launch and
// one activation residency rather than bandwidth, but it also removes two
// command-buffer round trips per layer.
//
// All three matrices share `cols` and `group` (the loader guarantees this for a
// layer's Q/K/V projections) but have independent row counts, since GQA gives K
// and V fewer heads than Q.
#include <metal_stdlib>
using namespace metal;

constant uint kRowsPerThreadgroup = 4;

static inline float project(device const uint *packed,
                            device const half *scales,
                            device const half *biases,
                            device const half *x,
                            uint cols,
                            uint group,
                            uint row,
                            uint lane) {
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint words_per_group = group >> 3;
    const uint blocks = words >> 2;

    device const uint4 *wrow = reinterpret_cast<device const uint4 *>(packed + row * words);
    device const half *srow = scales + row * groups;
    device const half *brow = biases + row * groups;

    float acc = 0.0f;
    for (uint i = lane; i < blocks; i += 32) {
        const uint4 block = wrow[i];
        const uint g = (i << 2) / words_per_group;
        const float scale = float(srow[g]);
        const float bias = float(brow[g]);
        const uint k = i << 5;
        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            const uint word = block[b];
            const uint base = k + (b << 3);
            #pragma unroll
            for (uint j = 0; j < 8; j += 2) {
                const float q0 = float((word >> (4 * j)) & 0xFu);
                const float q1 = float((word >> (4 * j + 4)) & 0xFu);
                const float2 wv = float2(q0 * scale + bias, q1 * scale + bias);
                const float2 xv =
                    float2(float(x[base + j]), float(x[base + j + 1]));
                acc += dot(wv, xv);
            }
        }
    }
    return simd_sum(acc);
}

kernel void qkv_fused_gemv(device const half *x [[buffer(0)]],
                           device const uint *q_packed [[buffer(1)]],
                           device const half *q_scales [[buffer(2)]],
                           device const half *q_biases [[buffer(3)]],
                           device const uint *k_packed [[buffer(4)]],
                           device const half *k_scales [[buffer(5)]],
                           device const half *k_biases [[buffer(6)]],
                           device const uint *v_packed [[buffer(7)]],
                           device const half *v_scales [[buffer(8)]],
                           device const half *v_biases [[buffer(9)]],
                           device float *q_out [[buffer(10)]],
                           device float *k_out [[buffer(11)]],
                           device float *v_out [[buffer(12)]],
                           constant uint &cols [[buffer(13)]],
                           constant uint &group [[buffer(14)]],
                           constant uint &q_rows [[buffer(15)]],
                           constant uint &k_rows [[buffer(16)]],
                           constant uint &v_rows [[buffer(17)]],
                           uint tgid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid * kRowsPerThreadgroup + sgid;
    const bool lead = (lane == 0);
    if (row < q_rows) {
        const float q = project(q_packed, q_scales, q_biases, x, cols, group, row, lane);
        if (lead) {
            q_out[row] = q;
        }
    }
    if (row < k_rows) {
        const float k = project(k_packed, k_scales, k_biases, x, cols, group, row, lane);
        if (lead) {
            k_out[row] = k;
        }
    }
    if (row < v_rows) {
        const float v = project(v_packed, v_scales, v_biases, x, cols, group, row, lane);
        if (lead) {
            v_out[row] = v;
        }
    }
}
