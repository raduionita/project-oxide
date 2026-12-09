// Affine 8-bit quantized GEMV (M = 1).
//
// The high-fidelity end of the affine family: one byte per value, so a `uint4`
// block is 16 values. `group` must be a multiple of 16. This kernel exists to
// give the registry an accurate-but-large candidate for layers where 4-bit
// error is unacceptable (norms adjacent projections, small `lm_head` shards).
#include <metal_stdlib>
using namespace metal;

constant uint kRowsPerThreadgroup = 4;

kernel void gemv_q8(device const uint *packed [[buffer(0)]],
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

    const uint words = cols >> 2;            // 4 codes per uint32
    const uint groups = cols / group;
    const uint words_per_group = group >> 2;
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
        const uint k = i << 4; // 16 values per block

        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            const uint word = block[b];
            const uint base = k + (b << 2);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const float q = float((word >> (8 * j)) & 0xFFu);
                acc += (q * scale + bias) * float(x[base + j]);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}
