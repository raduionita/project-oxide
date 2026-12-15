// Affine 4-bit quantized GEMV (M = 1). This is the decode hot path: every
// token reads the whole weight matrix once, so the kernel is judged on
// achieved bandwidth, not FLOPs.
//
// Layout (MLX `affine`): `cols / 8` uint32 words per row, 8 nibbles per word,
// low nibble first. One fp16 scale and one fp16 bias per `group` values along
// the row; `group` is a multiple of 32 so a uint4 block never straddles one.
//
// One simdgroup owns one row, 32 lanes sweep it in 512-byte strides. The uint4
// load is the whole point: four independent 128-byte transactions per lane keep
// enough requests in flight to saturate the memory system.
#include <metal_stdlib>
using namespace metal;

// Source scales and biases are BF16; widen with a bit shift, never F16 rounding.
inline float bf16_value(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

constant uint kRowsPerThreadgroup = 4;

kernel void gemv_q4(device const uint *packed [[buffer(0)]],
                    device const half *scales [[buffer(1)]],
                    device const half *biases [[buffer(2)]],
                    device const float *x [[buffer(3)]],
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

    const uint words = cols >> 3;            // uint32 words per row
    const uint groups = cols / group;        // scale/bias pairs per row
    const uint words_per_group = group >> 3; // words covered by one scale pair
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
        const uint k = i << 5; // 32 values per block

        // Four words, eight nibbles each, four independent accumulator chains.
        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            const uint word = block[b];
            #pragma unroll
            for (uint j = 0; j < 8; j += 2) {
                const float q0 = float((word >> (4 * j)) & 0xFu);
                const float q1 = float((word >> (4 * j + 4)) & 0xFu);
                const float2 wv = float2(q0 * scale + bias, q1 * scale + bias);
                const float2 xv =
                    float2(x[k + (b << 3) + j], x[k + (b << 3) + j + 1]);
                acc += dot(wv, xv);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

kernel void gemv_q4_bf16(device const uint *packed [[buffer(0)]],
                    device const ushort *scales [[buffer(1)]],
                    device const ushort *biases [[buffer(2)]],
                    device const float *x [[buffer(3)]],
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

    const uint words = cols >> 3;            // uint32 words per row
    const uint groups = cols / group;        // scale/bias pairs per row
    const uint words_per_group = group >> 3; // words covered by one scale pair
    const uint blocks = words >> 2;          // uint4 blocks per row

    device const uint4 *wrow = reinterpret_cast<device const uint4 *>(packed + row * words);
    device const ushort *srow = scales + row * groups;
    device const ushort *brow = biases + row * groups;

    float acc = 0.0f;
    for (uint i = lane; i < blocks; i += 32) {
        const uint4 block = wrow[i];
        const uint g = (i << 2) / words_per_group;
        const float scale = bf16_value(srow[g]);
        const float bias = bf16_value(brow[g]);
        const uint k = i << 5; // 32 values per block

        // Four words, eight nibbles each, four independent accumulator chains.
        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            const uint word = block[b];
            #pragma unroll
            for (uint j = 0; j < 8; j += 2) {
                const float q0 = float((word >> (4 * j)) & 0xFu);
                const float q1 = float((word >> (4 * j + 4)) & 0xFu);
                const float2 wv = float2(q0 * scale + bias, q1 * scale + bias);
                const float2 xv =
                    float2(x[k + (b << 3) + j], x[k + (b << 3) + j + 1]);
                acc += dot(wv, xv);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}
