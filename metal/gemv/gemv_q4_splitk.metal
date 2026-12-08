// Split-K affine 4-bit GEMV.
//
// Decode is bandwidth-bound, so one threadgroup per row can leave the memory
// system idle when a row is short or when the grid does not fill the GPU. This
// variant splits each row's reduction across `splits` threadgroups and writes
// partial sums, which `gemv_reduce_splits` then adds in a single pass.
//
// `cols` must divide evenly into `splits` slices of whole `uint4` blocks
// (32 values each), so every slice starts on a group boundary.
#include <metal_stdlib>
using namespace metal;

// Source scales and biases are BF16; widen with a bit shift, never F16 rounding.
inline float bf16_value(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

constant uint kRowsPerThreadgroup = 4;

kernel void gemv_q4_splitk(device const uint *packed [[buffer(0)]],
                           device const half *scales [[buffer(1)]],
                           device const half *biases [[buffer(2)]],
                           device const float *x [[buffer(3)]],
                           device float *partial [[buffer(4)]],
                           constant uint &cols [[buffer(5)]],
                           constant uint &group [[buffer(6)]],
                           constant uint &rows [[buffer(7)]],
                           constant uint &splits [[buffer(8)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint split = tgid.y;
    const uint row = tgid.x * kRowsPerThreadgroup + sgid;
    if (row >= rows) {
        return;
    }
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint words_per_group = group >> 3;
    // Blocks handled by one split.
    const uint per_split = (words >> 2) / splits;
    const uint first = (split * per_split);
    const uint last = first + per_split;

    device const uint4 *wrow = reinterpret_cast<device const uint4 *>(packed + row * words);
    device const half *srow = scales + row * groups;
    device const half *brow = biases + row * groups;

    float acc = 0.0f;
    for (uint i = first + lane; i < last; i += 32) {
        const uint4 block = wrow[i];
        const uint g = (i << 2) / words_per_group;
        const float scale = float(srow[g]);
        const float bias = float(brow[g]);
        const uint k = i << 5;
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
        partial[split * rows + row] = acc;
    }
}

kernel void gemv_q4_splitk_bf16(device const uint *packed [[buffer(0)]],
                           device const ushort *scales [[buffer(1)]],
                           device const ushort *biases [[buffer(2)]],
                           device const float *x [[buffer(3)]],
                           device float *partial [[buffer(4)]],
                           constant uint &cols [[buffer(5)]],
                           constant uint &group [[buffer(6)]],
                           constant uint &rows [[buffer(7)]],
                           constant uint &splits [[buffer(8)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint split = tgid.y;
    const uint row = tgid.x * kRowsPerThreadgroup + sgid;
    if (row >= rows) {
        return;
    }
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint words_per_group = group >> 3;
    // Blocks handled by one split.
    const uint per_split = (words >> 2) / splits;
    const uint first = (split * per_split);
    const uint last = first + per_split;

    device const uint4 *wrow = reinterpret_cast<device const uint4 *>(packed + row * words);
    device const ushort *srow = scales + row * groups;
    device const ushort *brow = biases + row * groups;

    float acc = 0.0f;
    for (uint i = first + lane; i < last; i += 32) {
        const uint4 block = wrow[i];
        const uint g = (i << 2) / words_per_group;
        const float scale = bf16_value(srow[g]);
        const float bias = bf16_value(brow[g]);
        const uint k = i << 5;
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
        partial[split * rows + row] = acc;
    }
}

kernel void gemv_reduce_splits(device const float *partial [[buffer(0)]],
                               device float *y [[buffer(1)]],
                               constant uint &rows [[buffer(2)]],
                               constant uint &splits [[buffer(3)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= rows) {
        return;
    }
    float sum = 0.0f;
    for (uint s = 0; s < splits; ++s) {
        sum += partial[s * rows + gid];
    }
    y[gid] = sum;
}
