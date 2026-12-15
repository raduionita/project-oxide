// Affine 4-bit and 8-bit GEMV over a small block of activation rows (M <= 8).
//
// The tiled GEMMs read each weight once per 32-row output tile, which is right
// for prefill but leaves the memory system idle when M is 7 or 8: the tile is
// mostly padding and every element goes through a threadgroup barrier. This
// kernel keeps the GEMV shape that already reaches decode bandwidth, then gives
// each lane four weight rows and eight accumulators per row, so one x load and
// one weight load feed every activation row.
//
// One simdgroup owns four weight rows, 32 lanes sweep each row in uint4 blocks,
// and the 4 x 8 accumulator grid is reduced with `simd_sum` at the end.
#include <metal_stdlib>
using namespace metal;

// Source scales and biases are BF16; widen with a bit shift, never F16 rounding.
inline float bf16_value(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

constant uint kRowsPerSimdgroup = 4;
constant uint kRowsPerThreadgroup = 16;
constant uint kMaxBatch = 8;

// Decodes one 4-bit pair, `j` even, and returns the dequantized values.
static inline float2 q4_pair(uint word, float scale, float bias, uint j) {
    const float q0 = float((word >> (4 * j)) & 0xFu);
    const float q1 = float((word >> (4 * j + 4)) & 0xFu);
    return float2(q0 * scale + bias, q1 * scale + bias);
}

// 8-bit codes: four values per word, group size a multiple of four.
kernel void gemm_rows_q8(device const uint *packed [[buffer(0)]],
                         device const half *scales [[buffer(1)]],
                         device const half *biases [[buffer(2)]],
                         device const float *x [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         constant uint &cols [[buffer(5)]],
                         constant uint &group [[buffer(6)]],
                         constant uint &rows [[buffer(7)]],
                         constant uint &batch [[buffer(8)]],
                         uint tgid [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint base = tgid * kRowsPerThreadgroup + sgid * kRowsPerSimdgroup;
    if (base >= rows) {
        return;
    }
    const uint count_rows = min(kRowsPerSimdgroup, rows - base);
    const uint count = min(batch, kMaxBatch);

    const uint words = cols >> 2;
    const uint groups = cols / group;
    const uint words_per_group = group >> 2;
    const uint blocks = words >> 2;

    device const uint4 *wrow0 = reinterpret_cast<device const uint4 *>(packed + (base + 0) * words);
    device const uint4 *wrow1 = reinterpret_cast<device const uint4 *>(packed + (base + 1) * words);
    device const uint4 *wrow2 = reinterpret_cast<device const uint4 *>(packed + (base + 2) * words);
    device const uint4 *wrow3 = reinterpret_cast<device const uint4 *>(packed + (base + 3) * words);
    device const half *srow0 = scales + (base + 0) * groups;
    device const half *srow1 = scales + (base + 1) * groups;
    device const half *srow2 = scales + (base + 2) * groups;
    device const half *srow3 = scales + (base + 3) * groups;
    device const half *brow0 = biases + (base + 0) * groups;
    device const half *brow1 = biases + (base + 1) * groups;
    device const half *brow2 = biases + (base + 2) * groups;
    device const half *brow3 = biases + (base + 3) * groups;

    float acc[4][kMaxBatch] = {};

    for (uint i = lane; i < blocks; i += 32) {
        const uint4 blk0 = wrow0[i];
        const uint4 blk1 = count_rows > 1 ? wrow1[i] : uint4(0);
        const uint4 blk2 = count_rows > 2 ? wrow2[i] : uint4(0);
        const uint4 blk3 = count_rows > 3 ? wrow3[i] : uint4(0);
        // The group index only depends on `i`, so one lookup serves four rows.
        const uint g = (i << 2) / words_per_group;
        const float s0 = float(srow0[g]);
        const float b0 = float(brow0[g]);
        const float s1 = count_rows > 1 ? float(srow1[g]) : 0.0f;
        const float b1 = count_rows > 1 ? float(brow1[g]) : 0.0f;
        const float s2 = count_rows > 2 ? float(srow2[g]) : 0.0f;
        const float b2 = count_rows > 2 ? float(brow2[g]) : 0.0f;
        const float s3 = count_rows > 3 ? float(srow3[g]) : 0.0f;
        const float b3 = count_rows > 3 ? float(brow3[g]) : 0.0f;
        const uint k = i << 4;

        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            const uint base_k = k + (b << 2);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint at = base_k + j;
                // One x value per activation row, reused by all four weight rows.
                float xv[kMaxBatch];
                #pragma unroll
                for (uint r = 0; r < kMaxBatch; ++r) {
                    if (r < count) {
                        xv[r] = x[r * cols + at];
                    }
                }
                const uint w0 = (blk0[b] >> (8 * j)) & 0xFFu;
                #pragma unroll
                for (uint r = 0; r < kMaxBatch; ++r) {
                    if (r < count) {
                        acc[0][r] += (float(w0) * s0 + b0) * xv[r];
                    }
                }
                if (count_rows > 1) {
                    const uint w1 = (blk1[b] >> (8 * j)) & 0xFFu;
                    #pragma unroll
                    for (uint r = 0; r < kMaxBatch; ++r) {
                        if (r < count) {
                            acc[1][r] += (float(w1) * s1 + b1) * xv[r];
                        }
                    }
                }
                if (count_rows > 2) {
                    const uint w2 = (blk2[b] >> (8 * j)) & 0xFFu;
                    #pragma unroll
                    for (uint r = 0; r < kMaxBatch; ++r) {
                        if (r < count) {
                            acc[2][r] += (float(w2) * s2 + b2) * xv[r];
                        }
                    }
                }
                if (count_rows > 3) {
                    const uint w3 = (blk3[b] >> (8 * j)) & 0xFFu;
                    #pragma unroll
                    for (uint r = 0; r < kMaxBatch; ++r) {
                        if (r < count) {
                            acc[3][r] += (float(w3) * s3 + b3) * xv[r];
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint rw = 0; rw < kRowsPerSimdgroup; ++rw) {
        if (rw < count_rows) {
            #pragma unroll
            for (uint r = 0; r < kMaxBatch; ++r) {
                if (r < count) {
                    const float total = simd_sum(acc[rw][r]);
                    if (lane == 0) {
                        y[r * rows + base + rw] = total;
                    }
                }
            }
        }
    }
}

// 4-bit codes: eight values per word, group size a multiple of eight.
kernel void gemm_rows_q4(device const uint *packed [[buffer(0)]],
                         device const half *scales [[buffer(1)]],
                         device const half *biases [[buffer(2)]],
                         device const float *x [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         constant uint &cols [[buffer(5)]],
                         constant uint &group [[buffer(6)]],
                         constant uint &rows [[buffer(7)]],
                         constant uint &batch [[buffer(8)]],
                         uint tgid [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint base = tgid * kRowsPerThreadgroup + sgid * kRowsPerSimdgroup;
    if (base >= rows) {
        return;
    }
    const uint count_rows = min(kRowsPerSimdgroup, rows - base);
    const uint count = min(batch, kMaxBatch);

    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint words_per_group = group >> 3;
    const uint blocks = words >> 2;

    device const uint4 *wrow0 = reinterpret_cast<device const uint4 *>(packed + (base + 0) * words);
    device const uint4 *wrow1 = reinterpret_cast<device const uint4 *>(packed + (base + 1) * words);
    device const uint4 *wrow2 = reinterpret_cast<device const uint4 *>(packed + (base + 2) * words);
    device const uint4 *wrow3 = reinterpret_cast<device const uint4 *>(packed + (base + 3) * words);
    device const half *srow0 = scales + (base + 0) * groups;
    device const half *srow1 = scales + (base + 1) * groups;
    device const half *srow2 = scales + (base + 2) * groups;
    device const half *srow3 = scales + (base + 3) * groups;
    device const half *brow0 = biases + (base + 0) * groups;
    device const half *brow1 = biases + (base + 1) * groups;
    device const half *brow2 = biases + (base + 2) * groups;
    device const half *brow3 = biases + (base + 3) * groups;

    float acc[4][kMaxBatch] = {};

    for (uint i = lane; i < blocks; i += 32) {
        const uint4 blk0 = wrow0[i];
        const uint4 blk1 = count_rows > 1 ? wrow1[i] : uint4(0);
        const uint4 blk2 = count_rows > 2 ? wrow2[i] : uint4(0);
        const uint4 blk3 = count_rows > 3 ? wrow3[i] : uint4(0);
        const uint g = (i << 2) / words_per_group;
        const float s0 = float(srow0[g]);
        const float b0 = float(brow0[g]);
        const float s1 = count_rows > 1 ? float(srow1[g]) : 0.0f;
        const float b1 = count_rows > 1 ? float(brow1[g]) : 0.0f;
        const float s2 = count_rows > 2 ? float(srow2[g]) : 0.0f;
        const float b2 = count_rows > 2 ? float(brow2[g]) : 0.0f;
        const float s3 = count_rows > 3 ? float(srow3[g]) : 0.0f;
        const float b3 = count_rows > 3 ? float(brow3[g]) : 0.0f;
        const uint k = i << 5;

        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            #pragma unroll
            for (uint j = 0; j < 8; j += 2) {
                const uint at = k + (b << 3) + j;
                float2 xv[kMaxBatch];
                #pragma unroll
                for (uint r = 0; r < kMaxBatch; ++r) {
                    if (r < count) {
                        xv[r] = float2(x[r * cols + at], x[r * cols + at + 1]);
                    }
                }
                const float2 w0 = q4_pair(blk0[b], s0, b0, j);
                #pragma unroll
                for (uint r = 0; r < kMaxBatch; ++r) {
                    if (r < count) {
                        acc[0][r] += dot(w0, xv[r]);
                    }
                }
                if (count_rows > 1) {
                    const float2 w1 = q4_pair(blk1[b], s1, b1, j);
                    #pragma unroll
                    for (uint r = 0; r < kMaxBatch; ++r) {
                        if (r < count) {
                            acc[1][r] += dot(w1, xv[r]);
                        }
                    }
                }
                if (count_rows > 2) {
                    const float2 w2 = q4_pair(blk2[b], s2, b2, j);
                    #pragma unroll
                    for (uint r = 0; r < kMaxBatch; ++r) {
                        if (r < count) {
                            acc[2][r] += dot(w2, xv[r]);
                        }
                    }
                }
                if (count_rows > 3) {
                    const float2 w3 = q4_pair(blk3[b], s3, b3, j);
                    #pragma unroll
                    for (uint r = 0; r < kMaxBatch; ++r) {
                        if (r < count) {
                            acc[3][r] += dot(w3, xv[r]);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint rw = 0; rw < kRowsPerSimdgroup; ++rw) {
        if (rw < count_rows) {
            #pragma unroll
            for (uint r = 0; r < kMaxBatch; ++r) {
                if (r < count) {
                    const float total = simd_sum(acc[rw][r]);
                    if (lane == 0) {
                        y[r * rows + base + rw] = total;
                    }
                }
            }
        }
    }
}

// Same 4-bit kernel over the checkpoint's unchanged BF16 side channels.
kernel void gemm_rows_q4_bf16(device const uint *packed [[buffer(0)]],
                         device const ushort *scales [[buffer(1)]],
                         device const ushort *biases [[buffer(2)]],
                         device const float *x [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         constant uint &cols [[buffer(5)]],
                         constant uint &group [[buffer(6)]],
                         constant uint &rows [[buffer(7)]],
                         constant uint &batch [[buffer(8)]],
                         uint tgid [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint base = tgid * kRowsPerThreadgroup + sgid * kRowsPerSimdgroup;
    if (base >= rows) {
        return;
    }
    const uint count_rows = min(kRowsPerSimdgroup, rows - base);
    const uint count = min(batch, kMaxBatch);

    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint words_per_group = group >> 3;
    const uint blocks = words >> 2;

    device const uint4 *wrow0 = reinterpret_cast<device const uint4 *>(packed + (base + 0) * words);
    device const uint4 *wrow1 = reinterpret_cast<device const uint4 *>(packed + (base + 1) * words);
    device const uint4 *wrow2 = reinterpret_cast<device const uint4 *>(packed + (base + 2) * words);
    device const uint4 *wrow3 = reinterpret_cast<device const uint4 *>(packed + (base + 3) * words);
    device const ushort *srow0 = scales + (base + 0) * groups;
    device const ushort *srow1 = scales + (base + 1) * groups;
    device const ushort *srow2 = scales + (base + 2) * groups;
    device const ushort *srow3 = scales + (base + 3) * groups;
    device const ushort *brow0 = biases + (base + 0) * groups;
    device const ushort *brow1 = biases + (base + 1) * groups;
    device const ushort *brow2 = biases + (base + 2) * groups;
    device const ushort *brow3 = biases + (base + 3) * groups;

    float acc[4][kMaxBatch] = {};

    for (uint i = lane; i < blocks; i += 32) {
        const uint4 blk0 = wrow0[i];
        const uint4 blk1 = count_rows > 1 ? wrow1[i] : uint4(0);
        const uint4 blk2 = count_rows > 2 ? wrow2[i] : uint4(0);
        const uint4 blk3 = count_rows > 3 ? wrow3[i] : uint4(0);
        const uint g = (i << 2) / words_per_group;
        const float s0 = bf16_value(srow0[g]);
        const float b0 = bf16_value(brow0[g]);
        const float s1 = count_rows > 1 ? bf16_value(srow1[g]) : 0.0f;
        const float b1 = count_rows > 1 ? bf16_value(brow1[g]) : 0.0f;
        const float s2 = count_rows > 2 ? bf16_value(srow2[g]) : 0.0f;
        const float b2 = count_rows > 2 ? bf16_value(brow2[g]) : 0.0f;
        const float s3 = count_rows > 3 ? bf16_value(srow3[g]) : 0.0f;
        const float b3 = count_rows > 3 ? bf16_value(brow3[g]) : 0.0f;
        const uint k = i << 5;

        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            #pragma unroll
            for (uint j = 0; j < 8; j += 2) {
                const uint at = k + (b << 3) + j;
                float2 xv[kMaxBatch];
                #pragma unroll
                for (uint r = 0; r < kMaxBatch; ++r) {
                    if (r < count) {
                        xv[r] = float2(x[r * cols + at], x[r * cols + at + 1]);
                    }
                }
                const float2 w0 = q4_pair(blk0[b], s0, b0, j);
                #pragma unroll
                for (uint r = 0; r < kMaxBatch; ++r) {
                    if (r < count) {
                        acc[0][r] += dot(w0, xv[r]);
                    }
                }
                if (count_rows > 1) {
                    const float2 w1 = q4_pair(blk1[b], s1, b1, j);
                    #pragma unroll
                    for (uint r = 0; r < kMaxBatch; ++r) {
                        if (r < count) {
                            acc[1][r] += dot(w1, xv[r]);
                        }
                    }
                }
                if (count_rows > 2) {
                    const float2 w2 = q4_pair(blk2[b], s2, b2, j);
                    #pragma unroll
                    for (uint r = 0; r < kMaxBatch; ++r) {
                        if (r < count) {
                            acc[2][r] += dot(w2, xv[r]);
                        }
                    }
                }
                if (count_rows > 3) {
                    const float2 w3 = q4_pair(blk3[b], s3, b3, j);
                    #pragma unroll
                    for (uint r = 0; r < kMaxBatch; ++r) {
                        if (r < count) {
                            acc[3][r] += dot(w3, xv[r]);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint rw = 0; rw < kRowsPerSimdgroup; ++rw) {
        if (rw < count_rows) {
            #pragma unroll
            for (uint r = 0; r < kMaxBatch; ++r) {
                if (r < count) {
                    const float total = simd_sum(acc[rw][r]);
                    if (lane == 0) {
                        y[r * rows + base + rw] = total;
                    }
                }
            }
        }
    }
}
