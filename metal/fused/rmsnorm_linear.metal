// Fused RMSNorm + affine-4-bit GEMV.
//
// Separate kernels would write the normalized activation to memory and read it
// back for the projection. At decode that round trip is a visible cost, so this
// kernel computes the row's inverse RMS with one simd reduction and then folds
// the normalization into the weight sweep: the normalized value never exists in
// memory.
//
// One simdgroup owns one output row; `group` must be a multiple of 32, exactly
// like `gemv_q4`.
#include <metal_stdlib>
using namespace metal;

constant uint kRowsPerThreadgroup = 4;

kernel void rmsnorm_linear(device const half *x [[buffer(0)]],
                           device const half *norm [[buffer(1)]],
                           device const uint *packed [[buffer(2)]],
                           device const half *scales [[buffer(3)]],
                           device const half *biases [[buffer(4)]],
                           device float *y [[buffer(5)]],
                           constant uint &cols [[buffer(6)]],
                           constant uint &group [[buffer(7)]],
                           constant uint &rows [[buffer(8)]],
                           constant float &eps [[buffer(9)]],
                           uint tgid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid * kRowsPerThreadgroup + sgid;
    if (row >= rows) {
        return;
    }

    float ss = 0.0f;
    for (uint i = lane; i < cols; i += 32) {
        const float v = float(x[i]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / float(cols) + eps);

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
                    float2(float(x[base + j]) * inv * float(norm[base + j]),
                           float(x[base + j + 1]) * inv * float(norm[base + j + 1]));
                acc += dot(wv, xv);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}
