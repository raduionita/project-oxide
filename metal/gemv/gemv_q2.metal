// Affine 2-bit quantized GEMV (M = 1).
//
// Same structure as `gemv_q4`: one simdgroup per row, `uint4` loads, four
// independent accumulator chains. The narrower codes mean twice as many values
// per word (16), so a `uint4` block covers 64 values and therefore one whole
// 64-value group: `group` must be a multiple of 64 or a block would straddle a
// scale/bias pair. The 2-bit format is for weights whose distribution is close
// to uniform; it is the lowest-fidelity path in the engine.
#include <metal_stdlib>
using namespace metal;

constant uint kRowsPerThreadgroup = 4;

kernel void gemv_q2(device const uint *packed [[buffer(0)]],
                    device const half *scales [[buffer(1)]],
                    device const half *biases [[buffer(2)]],
                    device const half *x [[buffer(3)]],
                    device float *y [[buffer(4)]],
                    constant uint &cols [[buffer(5)]],
                    constant uint &group [[buffer(6)]],
                    constant uint &rows [[buffer(7)]],
                    uint tgid [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid * kRowsPerThreadgroup + sgid;
    if (row >= rows) {
        return;
    }

    const uint words = cols >> 4;            // 16 codes per uint32
    const uint groups = cols / group;
    const uint words_per_group = group >> 4;
    const uint blocks = words >> 2;          // uint4 blocks per row

    device const uint4 *wrow = reinterpret_cast<device const uint4 *>(packed + row * words);
    device const half *srow = scales + row * groups;
    device const half *brow = biases + row * groups;

    float acc = 0.0f;
    for (uint i = lane; i < blocks; i += 32) {
        const uint4 block = wrow[i];
        const uint g = (i << 2) / words_per_group;
        const float scale = float(srow[g]);
        const float bias = float(brow[g]);
        const uint k = i << 6; // 64 values per block

        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            const uint word = block[b];
            const uint base = k + (b << 4);
            #pragma unroll
            for (uint j = 0; j < 16; j += 4) {
                const float4 q = float4(float((word >> (2 * j)) & 0x3u),
                                        float((word >> (2 * j + 2)) & 0x3u),
                                        float((word >> (2 * j + 4)) & 0x3u),
                                        float((word >> (2 * j + 6)) & 0x3u));
                const float4 wv = q * scale + bias;
                const float4 xv = float4(float(x[base + j]), float(x[base + j + 1]),
                                         float(x[base + j + 2]), float(x[base + j + 3]));
                acc += dot(wv, xv);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}
