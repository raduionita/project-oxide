#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Source scales and biases are BF16; widen with a bit shift, never F16 rounding.
inline float bf16_value(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float side_float(half value) { return float(value); }
inline float side_float(ushort bits) { return bf16_value(bits); }

// Shared 4-bit and reduction helpers, same math as the decode kernels.
inline float group_sum(float value, threadgroup float *shared, uint tid, uint lsize) {
    value = simd_sum(value);
    if ((tid & 31u) == 0u) {
        shared[tid >> 5] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint index = 0; index < lsize / 32u; ++index) {
        total += shared[index];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// One packed 4-bit block row against the float input, left unsummed.
inline float q4_block(device const uint4 *wrow,
                      device const ushort *srow,
                      device const ushort *brow,
                      device const float *x,
                      uint at,
                      uint words_per_group) {
    const uint4 block = wrow[at];
    const uint g = (at << 2) / words_per_group;
    const float scale = bf16_value(srow[g]);
    const float bias = bf16_value(brow[g]);
    const uint base = at << 5;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float acc = 0.0f;
    #pragma unroll
    for (uint b = 0; b < 4; ++b) {
        const uint word = block[b];
        #pragma unroll
        for (uint j = 0; j < 8; j += 4) {
            const float4 wv = float4(float((word >> (4 * j)) & 0xFu),
                                     float((word >> (4 * j + 4)) & 0xFu),
                                     float((word >> (4 * j + 8)) & 0xFu),
                                     float((word >> (4 * j + 12)) & 0xFu)) *
                              scale + float4(bias);
            acc += dot(wv, x4[(base + (b << 3) + j) >> 2]);
        }
    }
    return acc;
}

// Same but only `stride` blocks in flight, for a row split across lanes.
inline float q4_span(device const uint4 *wrow,
                     device const ushort *srow,
                     device const ushort *brow,
                     device const float *x,
                     uint start,
                     uint stride,
                     uint nblocks,
                     uint words_per_group) {
    float acc = 0.0f;
    uint i = start;
    const uint step = 4u * stride;
    for (; i + 3u * stride < nblocks; i += step) {
        #pragma unroll
        for (uint part = 0; part < 4u; ++part) {
            acc += q4_block(wrow, srow, brow, x, i + part * stride, words_per_group);
        }
    }
    for (; i < nblocks; i += stride) {
        acc += q4_block(wrow, srow, brow, x, i, words_per_group);
    }
    return acc;
}

// Grouped 4-bit GEMM over expert-sorted assignments.
//
// One threadgroup owns a 64x64 tile of one expert's matrix, and the tile rows
// are the assignments routed to that expert, so a weight row is read once for
// the whole group instead of once per token. Rows are padded to 64 per group
// because a fragment store always writes eight of them.
kernel void moe_gather_q4(device const uint *packed [[buffer(0)]],
                          device const ushort *scales [[buffer(1)]],
                          device const ushort *biases [[buffer(2)]],
                          device const float *x [[buffer(3)]],
                          device float *y [[buffer(4)]],
                          device const uint *poffsets [[buffer(5)]],
                          device const uint *counts [[buffer(6)]],
                          device const uint *assign [[buffer(7)]],
                          constant uint *p [[buffer(8)]],
                          uint3 tgid [[threadgroup_position_in_grid]],
                          uint3 local [[thread_position_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint expert = tgid.y;
    const uint x_is_pad = p[3];
    const uint count = counts[expert];
    if (count == 0u) {
        return;
    }
    const uint start = poffsets[expert];
    // A couple of threadgroups split one expert's groups so no tail sets the makespan.
    const uint zstride = p[4] * 64u;
    for (uint row0 = tgid.z * 64u; row0 < count; row0 += zstride) {
    // Rows past this are padding and never read back.
    const uint valid = min(64u, count - row0);

    const uint tp = local.x;
    const uint sgid = tp >> 5;
    const uint nwidth = 64u;
    // One extra half per row keeps the transposed stores off the same bank.
    const uint wstride = nwidth + 1u;
    const uint mwidth = 64u;
    const uint kstep = 32u;
    const uint n0 = tgid.x * nwidth;
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint steps = (cols + kstep - 1u) / kstep;
    // The expert matrices sit back to back, so one base index picks the block.
    const uint wbase = expert * rows;

    threadgroup half w_tile[wstride * kstep];
    threadgroup half x_tile[mwidth * kstep];

    auto load = [&](uint t) {
        const uint k0 = t * kstep;
        // 128 threads unpack 256 words, two per thread.
        for (uint w = 0; w < 2u; ++w) {
            const uint slot = tp + w * 128u;
            const uint n = slot >> 2;
            const uint word_at = slot & 3u;
            const uint k = k0 + word_at * 8u;
            uint word = 0u;
            if (n0 + n < rows && k < cols) {
                word = packed[(wbase + n0 + n) * words + (k >> 3)];
            }
            const float s = bf16_value(scales[(wbase + n0 + n) * groups + k / group]);
            const float b = bf16_value(biases[(wbase + n0 + n) * groups + k / group]);
            for (uint j = 0; j < 8u; ++j) {
                w_tile[(word_at * 8u + j) * wstride + n] =
                    half(float((word >> (4u * j)) & 0xFu) * s + b);
            }
        }
        // Sixteen activation values per thread, gathered per assignment row.
        for (uint i = 0; i < 16u; ++i) {
            const uint at = tp + i * 128u;
            const uint m = at >> 5;
            const uint kk = at & 31u;
            float v = 0.0f;
            if (m < valid && k0 + kk < cols) {
                // The down pass reads the slot-major activation, so no token indirection.
                const uint src = x_is_pad != 0u ? start + row0 + m : assign[start + row0 + m];
                v = x[src * cols + k0 + kk];
            }
            x_tile[m * kstep + kk] = half(v);
        }
    };

    load(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Four simdgroups cover the 64x64 tile as a 2x2 grid of 32x32 corners.
    const uint sm = (sgid & 1u) * 32u;
    const uint sn = (sgid >> 1) * 32u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint t = 0; t < steps; ++t) {
        const uint ks = min(kstep, cols - t * kstep);
        for (uint kk = 0; kk < ks; kk += 8u) {
            simdgroup_half8x8 a[4];
            simdgroup_half8x8 b[4];
            for (uint i = 0; i < 4u; ++i) {
                simdgroup_load(a[i], &x_tile[(sm + i * 8u) * kstep + kk], kstep);
            }
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(b[j], &w_tile[kk * wstride + sn + j * 8u], wstride);
            }
            for (uint i = 0; i < 4u; ++i) {
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1u < steps) {
            load(t + 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            // The group is padded to 64 rows, so every fragment store is in range.
            simdgroup_store(
                acc[i][j],
                &y[(start + row0 + sm + i * 8u) * rows + n0 + sn + j * 8u],
                rows);
        }
    }
    }
}

// Same grouped GEMM with a 16-row tile, which is the natural group size at
// prefill width and avoids padding three quarters of the work away.
// p = [cols, group, rows, x_is_pad]; x_is_pad reads activations by padded row.
template <uint kM, typename Side>
inline void moe_gather_tile(device const uint *packed,
                            device const Side *scales,
                            device const Side *biases,
                            device const float *x,
                            device float *y,
                            device const uint *poffsets,
                            device const uint *counts,
                            device const uint *assign,
                            constant uint *p,
                            uint3 tgid,
                            uint3 local,
                            threadgroup half *w_tile,
                            threadgroup half *x_tile) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint expert = tgid.y;
    const uint x_is_pad = p[3];
    const uint count = counts[expert];
    if (count == 0u) {
        return;
    }
    const uint start = poffsets[expert];
    // A few threadgroups split one expert's rows, so no group waits on a long tail.
    const uint zstride = p[4] * kM;
    for (uint row0 = tgid.z * kM; row0 < count; row0 += zstride) {
    const uint valid = min(kM, count - row0);

    const uint tp = local.x;
    const uint sgid = tp >> 5;
    const uint nwidth = 64u;
    // One extra half per row keeps the transposed stores off the same bank.
    const uint wstride = nwidth + 1u;
    const uint kstep = 32u;
    const uint n0 = tgid.x * nwidth;
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint steps = (cols + kstep - 1u) / kstep;
    const uint wbase = expert * rows;


    auto load = [&](uint t) {
        const uint k0 = t * kstep;
        // 64 threads unpack 256 words, four per thread.
        for (uint w = 0; w < 4u; ++w) {
            const uint slot = tp + w * 64u;
            const uint n = slot >> 2;
            const uint word_at = slot & 3u;
            const uint k = k0 + word_at * 8u;
            uint word = 0u;
            if (n0 + n < rows && k < cols) {
                word = packed[(wbase + n0 + n) * words + (k >> 3)];
            }
            const float s = side_float(scales[(wbase + n0 + n) * groups + k / group]);
            const float b = side_float(biases[(wbase + n0 + n) * groups + k / group]);
            for (uint j = 0; j < 8u; ++j) {
                w_tile[(word_at * 8u + j) * wstride + n] =
                    half(float((word >> (4u * j)) & 0xFu) * s + b);
            }
        }
        // Each thread gathers its slice of the tile's rows.
        for (uint i = 0; i < kM / 2u; ++i) {
            const uint at = tp + i * 64u;
            const uint m = at >> 5;
            const uint kk = at & 31u;
            float v = 0.0f;
            if (m < valid && k0 + kk < cols) {
                // The down pass reads the slot-major activation, so no token indirection.
                const uint src = x_is_pad != 0u ? start + row0 + m : assign[start + row0 + m];
                v = x[src * cols + k0 + kk];
            }
            x_tile[m * kstep + kk] = half(v);
        }
    };

    load(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Two simdgroups split the 64 columns; both cover all kM rows.
    const uint sn = sgid * 32u;
    simdgroup_float8x8 acc[kM / 8u][4];
    for (uint i = 0; i < kM / 8u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint t = 0; t < steps; ++t) {
        const uint ks = min(kstep, cols - t * kstep);
        for (uint kk = 0; kk < ks; kk += 8u) {
            simdgroup_half8x8 a[kM / 8u];
            simdgroup_half8x8 b[4];
            for (uint i = 0; i < kM / 8u; ++i) {
                simdgroup_load(a[i], &x_tile[(i * 8u) * kstep + kk], kstep);
            }
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(b[j], &w_tile[kk * wstride + sn + j * 8u], wstride);
            }
            for (uint i = 0; i < kM / 8u; ++i) {
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1u < steps) {
            load(t + 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = 0; i < kM / 8u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(
                acc[i][j],
                &y[(start + row0 + i * 8u) * rows + n0 + sn + j * 8u],
                rows);
        }
    }
    }
}

// A 16-row expert tile, for chunks that fill it.
kernel void moe_gather_q4_16(device const uint *packed [[buffer(0)]],
                             device const half *scales [[buffer(1)]],
                             device const half *biases [[buffer(2)]],
                             device const float *x [[buffer(3)]],
                             device float *y [[buffer(4)]],
                             device const uint *poffsets [[buffer(5)]],
                             device const uint *counts [[buffer(6)]],
                             device const uint *assign [[buffer(7)]],
                             constant uint *p [[buffer(8)]],
                             uint3 tgid [[threadgroup_position_in_grid]],
                             uint3 local [[thread_position_in_threadgroup]]) {
    threadgroup half w_tile[65u * 32u];
    threadgroup half x_tile[16u * 32u];
    moe_gather_tile<16u, half>(
        packed, scales, biases, x, y, poffsets, counts, assign, p, tgid, local, w_tile, x_tile);
}

// Same 16-row tile over the checkpoint's unchanged BF16 side channels.
kernel void moe_gather_q4_16_bf16(device const uint *packed [[buffer(0)]],
                                  device const ushort *scales [[buffer(1)]],
                                  device const ushort *biases [[buffer(2)]],
                                  device const float *x [[buffer(3)]],
                                  device float *y [[buffer(4)]],
                                  device const uint *poffsets [[buffer(5)]],
                                  device const uint *counts [[buffer(6)]],
                                  device const uint *assign [[buffer(7)]],
                                  constant uint *p [[buffer(8)]],
                                  uint3 tgid [[threadgroup_position_in_grid]],
                                  uint3 local [[thread_position_in_threadgroup]]) {
    threadgroup half w_tile[65u * 32u];
    threadgroup half x_tile[16u * 32u];
    moe_gather_tile<16u, ushort>(
        packed, scales, biases, x, y, poffsets, counts, assign, p, tgid, local, w_tile, x_tile);
}

// An 8-row expert tile: a verify step touches 1-2 rows an expert, so the
// 16-row tile spends half its MMAs on padding.
kernel void moe_gather_q4_8(device const uint *packed [[buffer(0)]],
                            device const ushort *scales [[buffer(1)]],
                            device const ushort *biases [[buffer(2)]],
                            device const float *x [[buffer(3)]],
                            device float *y [[buffer(4)]],
                            device const uint *poffsets [[buffer(5)]],
                            device const uint *counts [[buffer(6)]],
                            device const uint *assign [[buffer(7)]],
                            constant uint *p [[buffer(8)]],
                            uint3 tgid [[threadgroup_position_in_grid]],
                            uint3 local [[thread_position_in_threadgroup]]) {
    threadgroup half w_tile[65u * 32u];
    threadgroup half x_tile[8u * 32u];
    moe_gather_tile<8u, ushort>(
        packed, scales, biases, x, y, poffsets, counts, assign, p, tgid, local, w_tile, x_tile);
}

// Latency-friendly variant: 256 threads and 64-wide K steps put 18 independent
// loads in flight per thread, which is what the 64-thread tile was missing.
kernel void moe_gather_q4_wide(device const uint *packed [[buffer(0)]],
                               device const half *scales [[buffer(1)]],
                               device const half *biases [[buffer(2)]],
                               device const float *x [[buffer(3)]],
                               device float *y [[buffer(4)]],
                               device const uint *poffsets [[buffer(5)]],
                               device const uint *counts [[buffer(6)]],
                               device const uint *assign [[buffer(7)]],
                               constant uint *p [[buffer(8)]],
                               uint3 tgid [[threadgroup_position_in_grid]],
                               uint3 local [[thread_position_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint expert = tgid.y;
    const uint count = counts[expert];
    const uint row0 = tgid.z * 64u;
    if (row0 >= count) {
        return;
    }
    // The tail of a group is zero padded, never read back.
    const uint valid = min(64u, count - row0);
    const uint start = poffsets[expert];

    const uint tp = local.x;
    const uint sgid = tp >> 5;
    const uint nwidth = 64u;
    const uint mwidth = 64u;
    const uint kstep = 64u;
    const uint n0 = tgid.x * nwidth;
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint steps = (cols + kstep - 1u) / kstep;
    const uint wbase = expert * rows;

    threadgroup half w_tile[mwidth * kstep];
    threadgroup half x_tile[mwidth * kstep];

    auto load = [&](uint t) {
        const uint k0 = t * kstep;
        // Two words per thread cover the 512 words of the weight tile.
        for (uint w = 0; w < 2u; ++w) {
            const uint slot = tp + w * 256u;
            const uint n = slot >> 3;
            const uint word_at = slot & 7u;
            const uint k = k0 + word_at * 8u;
            uint word = 0u;
            if (n0 + n < rows && k < cols) {
                word = packed[(wbase + n0 + n) * words + (k >> 3)];
            }
            const uint at = (wbase + n0 + n) * groups + k / group;
            const half s = scales[at];
            const half b = biases[at];
            // The tile is transposed so the fragment load needs no flag.
            for (uint j = 0; j < 8u; ++j) {
                const half q = half((word >> (4u * j)) & 0xFu);
                w_tile[(word_at * 8u + j) * nwidth + n] = q * s + b;
            }
        }
        // Sixteen activation values per thread, gathered per assignment row.
        for (uint i = 0; i < 16u; ++i) {
            const uint at = tp + i * 256u;
            const uint m = at >> 6;
            const uint kk = at & 63u;
            float v = 0.0f;
            if (m < valid && k0 + kk < cols) {
                const uint token = assign[start + row0 + m];
                v = x[token * cols + k0 + kk];
            }
            x_tile[m * kstep + kk] = half(v);
        }
    };

    load(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Eight simdgroups cover the tile as a 2x4 grid of 32x16 corners.
    const uint sm = (sgid & 1u) * 32u;
    const uint sn = (sgid >> 1) * 16u;
    simdgroup_float8x8 acc[4][2];
    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint t = 0; t < steps; ++t) {
        const uint ks = min(kstep, cols - t * kstep);
        for (uint kk = 0; kk < ks; kk += 8u) {
            simdgroup_half8x8 a[4];
            simdgroup_half8x8 b[2];
            for (uint i = 0; i < 4u; ++i) {
                simdgroup_load(a[i], &x_tile[(sm + i * 8u) * kstep + kk], kstep);
            }
            for (uint j = 0; j < 2u; ++j) {
                simdgroup_load(b[j], &w_tile[kk * nwidth + sn + j * 8u], nwidth);
            }
            for (uint i = 0; i < 4u; ++i) {
                for (uint j = 0; j < 2u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1u < steps) {
            load(t + 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            simdgroup_store(
                acc[i][j],
                &y[(start + row0 + sm + i * 8u) * rows + n0 + sn + j * 8u],
                rows);
        }
    }
}

// Prefill width with a 16-row group pad: math stays proportional to the ~16
// assignments an expert sees at 512 rows instead of a padded 64.
// p = [cols, group, rows, x_is_pad, z_tiles]
kernel void moe_gather_q4_n128_m16(device const uint *packed [[buffer(0)]],
                                   device const ushort *scales [[buffer(1)]],
                                   device const ushort *biases [[buffer(2)]],
                                   device const float *x [[buffer(3)]],
                                   device float *y [[buffer(4)]],
                                   device const uint *poffsets [[buffer(5)]],
                                   device const uint *counts [[buffer(6)]],
                                   device const uint *assign [[buffer(7)]],
                                   constant uint *p [[buffer(8)]],
                                   uint3 tgid [[threadgroup_position_in_grid]],
                                   uint3 local [[thread_position_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint expert = tgid.y;
    const uint x_is_pad = p[3];
    const uint count = counts[expert];
    if (count == 0u) {
        return;
    }
    const uint start = poffsets[expert];
    // A couple of threadgroups split one expert's rows so a tail cannot set the makespan.
    const uint zstride = p[4] * 16u;
    for (uint row0 = tgid.z * 16u; row0 < count; row0 += zstride) {
    // Rows past this are padding and never read back.
    const uint valid = min(16u, count - row0);

    const uint tp = local.x;
    const uint sgid = tp >> 5;
    const uint nwidth = 128u;
    // One extra half per row keeps the transposed stores off the same bank.
    const uint wstride = nwidth + 1u;
    const uint kstep = 32u;
    const uint n0 = tgid.x * nwidth;
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint steps = (cols + kstep - 1u) / kstep;
    // The expert matrices sit back to back, so one base index picks the block.
    const uint wbase = expert * rows;


    threadgroup half w_tile[wstride * kstep];
    threadgroup half x_tile[16u * kstep];

    auto load = [&](uint t) {
        const uint k0 = t * kstep;
        // 256 threads unpack 512 words, two per thread.
        for (uint w = 0; w < 2u; ++w) {
            const uint slot = tp + w * 256u;
            const uint n = slot >> 2;
            const uint word_at = slot & 3u;
            const uint k = k0 + word_at * 8u;
            uint word = 0u;
            if (n0 + n < rows && k < cols) {
                word = packed[(wbase + n0 + n) * words + (k >> 3)];
            }
            const float s = bf16_value(scales[(wbase + n0 + n) * groups + k / group]);
            const float b = bf16_value(biases[(wbase + n0 + n) * groups + k / group]);
            for (uint j = 0; j < 8u; ++j) {
                w_tile[(word_at * 8u + j) * wstride + n] =
                    half(float((word >> (4u * j)) & 0xFu) * s + b);
            }
        }
        // Two activation values per thread cover the 16-row tile.
        for (uint i = 0; i < 2u; ++i) {
            const uint at = tp + i * 256u;
            const uint m = at >> 5;
            const uint kk = at & 31u;
            float v = 0.0f;
            if (m < valid && k0 + kk < cols) {
                // The down pass reads the slot-major activation, so no token indirection.
                const uint src = x_is_pad != 0u ? start + row0 + m : assign[start + row0 + m];
                v = x[src * cols + k0 + kk];
            }
            x_tile[m * kstep + kk] = half(v);
        }
    };

    load(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Eight simdgroups cover the 16x128 tile as a 2x4 grid of 8x32 bands.
    const uint sm = (sgid & 1u) * 8u;
    const uint sn = (sgid >> 1) * 32u;
    simdgroup_float8x8 acc[4];
    for (uint j = 0; j < 4u; ++j) {
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint t = 0; t < steps; ++t) {
        const uint ks = min(kstep, cols - t * kstep);
        for (uint kk = 0; kk < ks; kk += 8u) {
            simdgroup_half8x8 a[1];
            simdgroup_half8x8 b[4];
            simdgroup_load(a[0], &x_tile[sm * kstep + kk], kstep);
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(b[j], &w_tile[kk * wstride + sn + j * 8u], wstride);
            }
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_multiply_accumulate(acc[j], a[0], b[j], acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1u < steps) {
            load(t + 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint j = 0; j < 4u; ++j) {
        // The group is padded to 16 rows, so every fragment store is in range.
        simdgroup_store(
            acc[j],
            &y[(start + row0 + sm) * rows + n0 + sn + j * 8u],
            rows);
    }
    }
}

// Prefill-width grouped GEMM: the N tile doubles to 128 so one activation
// stage feeds twice the math, with eight warps covering it as a 2x4 of corners.
// p = [cols, group, rows, x_is_pad, z_tiles]
// The same gather tiled 32 rows by 128 columns: half the pad, same staged loads.
kernel void moe_gather_q4_m32(device const uint *packed [[buffer(0)]],
                              device const ushort *scales [[buffer(1)]],
                              device const ushort *biases [[buffer(2)]],
                              device const float *x [[buffer(3)]],
                              device float *y [[buffer(4)]],
                              device const uint *poffsets [[buffer(5)]],
                              device const uint *counts [[buffer(6)]],
                              device const uint *assign [[buffer(7)]],
                              constant uint *p [[buffer(8)]],
                              uint3 tgid [[threadgroup_position_in_grid]],
                              uint3 local [[thread_position_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint expert = tgid.y;
    const uint x_is_pad = p[3];
    const uint count = counts[expert];
    if (count == 0u) {
        return;
    }
    const uint start = poffsets[expert];
    const uint zstride = p[4] * 32u;
    for (uint row0 = tgid.z * 32u; row0 < count; row0 += zstride) {
    const uint valid = min(32u, count - row0);
    const uint tp = local.x;
    const uint sgid = tp >> 5;
    const uint nwidth = 128u;
    const uint wstride = nwidth + 1u;
    const uint kstep = 32u;
    const uint n0 = tgid.x * nwidth;
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint steps = (cols + kstep - 1u) / kstep;
    const uint wbase = expert * rows;

    threadgroup half w_tile[wstride * kstep];
    threadgroup half x_tile[32u * kstep];

    auto load = [&](uint t) {
        const uint k0 = t * kstep;
        if (tp < nwidth) {
            const uint n = tp;
            uint4 w4 = uint4(0u);
            if (n0 + n < rows && k0 < cols) {
                w4 = *reinterpret_cast<device const uint4 *>(
                    packed + (wbase + n0 + n) * words + (k0 >> 3));
            }
            const float s = bf16_value(scales[(wbase + n0 + n) * groups + k0 / group]);
            const float b = bf16_value(biases[(wbase + n0 + n) * groups + k0 / group]);
            for (uint j = 0; j < 32u; ++j) {
                const uint bits = (j < 8u) ? w4.x : (j < 16u) ? w4.y : (j < 24u) ? w4.z : w4.w;
                w_tile[j * wstride + n] =
                    half(float((bits >> (4u * (j & 7u))) & 0xFu) * s + b);
            }
        }
        for (uint i = 0; i < 8u; ++i) {
            const uint at = tp + i * 128u;
            const uint m = at >> 5;
            const uint kk = at & 31u;
            float v = 0.0f;
            if (m < valid && k0 + kk < cols) {
                const uint src = x_is_pad != 0u ? start + row0 + m : assign[start + row0 + m];
                v = x[src * cols + k0 + kk];
            }
            x_tile[m * kstep + kk] = half(v);
        }
    };

    load(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sn = sgid * 32u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint t = 0; t < steps; ++t) {
        const uint ks = min(kstep, cols - t * kstep);
        for (uint kk = 0; kk < ks; kk += 8u) {
            simdgroup_half8x8 a[4];
            simdgroup_half8x8 b[4];
            for (uint i = 0; i < 4u; ++i) {
                simdgroup_load(a[i], &x_tile[(i * 8u) * kstep + kk], kstep);
            }
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(b[j], &w_tile[kk * wstride + sn + j * 8u], wstride);
            }
            for (uint i = 0; i < 4u; ++i) {
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1u < steps) {
            load(t + 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(
                acc[i][j],
                &y[(start + row0 + i * 8u) * rows + n0 + sn + j * 8u],
                rows);
        }
    }
    }
}

kernel void moe_gather_q4_n128(device const uint *packed [[buffer(0)]],
                               device const ushort *scales [[buffer(1)]],
                               device const ushort *biases [[buffer(2)]],
                               device const float *x [[buffer(3)]],
                               device float *y [[buffer(4)]],
                               device const uint *poffsets [[buffer(5)]],
                               device const uint *counts [[buffer(6)]],
                               device const uint *assign [[buffer(7)]],
                               constant uint *p [[buffer(8)]],
                               uint3 tgid [[threadgroup_position_in_grid]],
                               uint3 local [[thread_position_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint expert = tgid.y;
    const uint x_is_pad = p[3];
    const uint count = counts[expert];
    if (count == 0u) {
        return;
    }
    const uint start = poffsets[expert];
    // A couple of threadgroups split one expert's rows so a tail cannot set the makespan.
    const uint zstride = p[4] * 64u;
    for (uint row0 = tgid.z * 64u; row0 < count; row0 += zstride) {
    // Rows past this are padding and never read back.
    const uint valid = min(64u, count - row0);

    const uint tp = local.x;
    const uint sgid = tp >> 5;
    const uint nwidth = 128u;
    // One extra half per row keeps the transposed stores off the same bank.
    const uint wstride = nwidth + 1u;
    const uint kstep = 32u;
    const uint n0 = tgid.x * nwidth;
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint steps = (cols + kstep - 1u) / kstep;
    // The expert matrices sit back to back, so one base index picks the block.
    const uint wbase = expert * rows;

    threadgroup half w_tile[wstride * kstep];
    threadgroup half x_tile[64u * kstep];


    auto load = [&](uint t) {
        const uint k0 = t * kstep;
        // One row per thread so the whole 32-wide stage arrives as a single load.
        if (tp < nwidth) {
            const uint n = tp;
            uint4 w4 = uint4(0u);
            if (n0 + n < rows && k0 < cols) {
                w4 = *reinterpret_cast<device const uint4 *>(
                    packed + (wbase + n0 + n) * words + (k0 >> 3));
            }
            const float s = bf16_value(scales[(wbase + n0 + n) * groups + k0 / group]);
            const float b = bf16_value(biases[(wbase + n0 + n) * groups + k0 / group]);
            for (uint j = 0; j < 32u; ++j) {
                const uint bits = (j < 8u) ? w4.x : (j < 16u) ? w4.y : (j < 24u) ? w4.z : w4.w;
                w_tile[j * wstride + n] =
                    half(float((bits >> (4u * (j & 7u))) & 0xFu) * s + b);
            }
        }
        // Each thread gathers its slice of the tile's rows.
        for (uint i = 0; i < 8u; ++i) {
            const uint at = tp + i * 256u;
            const uint m = at >> 5;
            const uint kk = at & 31u;
            float v = 0.0f;
            if (m < valid && k0 + kk < cols) {
                // The down pass reads the slot-major activation, so no token indirection.
                const uint src = x_is_pad != 0u ? start + row0 + m : assign[start + row0 + m];
                v = x[src * cols + k0 + kk];
            }
            x_tile[m * kstep + kk] = half(v);
        }
    };

    load(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Eight simdgroups cover the 64x128 tile as a 2x4 grid of 32x32 corners.
    const uint sm = (sgid & 1u) * 32u;
    const uint sn = (sgid >> 1) * 32u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint t = 0; t < steps; ++t) {
        const uint ks = min(kstep, cols - t * kstep);
        for (uint kk = 0; kk < ks; kk += 8u) {
            simdgroup_half8x8 a[4];
            simdgroup_half8x8 b[4];
            for (uint i = 0; i < 4u; ++i) {
                simdgroup_load(a[i], &x_tile[(sm + i * 8u) * kstep + kk], kstep);
            }
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(b[j], &w_tile[kk * wstride + sn + j * 8u], wstride);
            }
            for (uint i = 0; i < 4u; ++i) {
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1u < steps) {
            load(t + 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            // The group is padded to 64 rows, so every fragment store is in range.
            simdgroup_store(
                acc[i][j],
                &y[(start + row0 + sm + i * 8u) * rows + n0 + sn + j * 8u],
                rows);
        }
    }
    }
}

// Double-buffered 16x128 tile for mid-size chunks: experts average 16 rows at
// 502 prompt tokens, so this keeps the padding tight and the MMA pipe fed.
kernel void moe_gather_q4_m16d(device const uint *packed [[buffer(0)]],
                               device const ushort *scales [[buffer(1)]],
                               device const ushort *biases [[buffer(2)]],
                               device const float *x [[buffer(3)]],
                               device float *y [[buffer(4)]],
                               device const uint *poffsets [[buffer(5)]],
                               device const uint *counts [[buffer(6)]],
                               device const uint *assign [[buffer(7)]],
                               constant uint *p [[buffer(8)]],
                               threadgroup half *tile [[threadgroup(0)]],
                               uint3 tgid [[threadgroup_position_in_grid]],
                               uint3 local [[thread_position_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint expert = tgid.y;
    const uint x_is_pad = p[3];
    const uint count = counts[expert];
    if (count == 0u) {
        return;
    }
    const uint start = poffsets[expert];
    const uint zstride = p[4] * 16u;
    for (uint row0 = tgid.z * 16u; row0 < count; row0 += zstride) {
    const uint valid = min(16u, count - row0);
    const uint tp = local.x;
    const uint sgid = tp >> 5u;
    const uint nwidth = 128u;
    const uint wstride = 136u;
    const uint kstep = 32u;
    const uint mwidth = 16u;
    const uint n0 = tgid.x * nwidth;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint steps = (cols + kstep - 1u) / kstep;
    const uint wbase = expert * rows;
    threadgroup half *w_tile = tile;
    threadgroup half *x_tile = tile + 2u * wstride * kstep;

    auto load = [&](uint t, uint buf) {
        const uint k0 = t * kstep;
        {
            const uint nb = (tp & 31u) * 4u;
            const uint kb = (tp >> 5u) * 8u;
            const uint word = (k0 + kb) >> 3u;
            const uint gidx = (k0 + kb) / group;
            uint wr[4] = {0u, 0u, 0u, 0u};
            float sr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float br[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                if (n0 + nb + i < rows && k0 + kb < cols) {
                    wr[i] = packed[(wbase + n0 + nb + i) * words + word];
                    sr[i] = bf16_value(scales[(wbase + n0 + nb + i) * groups + gidx]);
                    br[i] = bf16_value(biases[(wbase + n0 + nb + i) * groups + gidx]);
                }
            }
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                threadgroup half4 *dst = reinterpret_cast<threadgroup half4 *>(
                    &w_tile[buf * wstride * kstep + (kb + j) * wstride + nb]);
                dst->x = half(float((wr[0] >> (4u * j)) & 0xFu) * sr[0] + br[0]);
                dst->y = half(float((wr[1] >> (4u * j)) & 0xFu) * sr[1] + br[1]);
                dst->z = half(float((wr[2] >> (4u * j)) & 0xFu) * sr[2] + br[2]);
                dst->w = half(float((wr[3] >> (4u * j)) & 0xFu) * sr[3] + br[3]);
            }
        }
        threadgroup half *xt = x_tile + buf * mwidth * kstep;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint at = tp + i * 128u;
            const uint m = at >> 5u;
            const uint kk = at & 31u;
            float v = 0.0f;
            if (m < valid && k0 + kk < cols) {
                const uint src = x_is_pad != 0u ? start + row0 + m : assign[start + row0 + m];
                v = x[src * cols + k0 + kk];
            }
            xt[m * kstep + kk] = half(v);
        }
    };

    load(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sn = sgid * 32u;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        if (t + 1u < steps) {
            load(t + 1u, buf ^ 1u);
        }
        const uint ks = min(kstep, cols - t * kstep);
        for (uint kk = 0u; kk < ks; kk += 8u) {
            simdgroup_half8x8 a[2];
            simdgroup_half8x8 b[4];
            for (uint i = 0u; i < 2u; ++i) {
                simdgroup_load(a[i], &x_tile[buf * mwidth * kstep + (i * 8u) * kstep + kk], kstep);
            }
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(b[j], &w_tile[buf * wstride * kstep + kk * wstride + sn + j * 8u], wstride);
            }
            for (uint i = 0u; i < 2u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(
                acc[i][j],
                &y[(start + row0 + i * 8u) * rows + n0 + sn + j * 8u],
                rows);
        }
    }
    }
}

// Double-buffered 64x128 tile for the routed pass, mirrors the dense k32d tile.
kernel void moe_gather_q4_n128_k32d(device const uint *packed [[buffer(0)]],
                                   device const ushort *scales [[buffer(1)]],
                                   device const ushort *biases [[buffer(2)]],
                                   device const float *x [[buffer(3)]],
                                   device float *y [[buffer(4)]],
                                   device const uint *poffsets [[buffer(5)]],
                                   device const uint *counts [[buffer(6)]],
                                   device const uint *assign [[buffer(7)]],
                                   constant uint *p [[buffer(8)]],
                                   device const float *silu_gate [[buffer(9)]],
                                   device const float *slot_scale [[buffer(10)]],
                                   threadgroup half *tile [[threadgroup(0)]],
                                   uint3 tgid [[threadgroup_position_in_grid]],
                                   uint tp [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint expert = tgid.y;
    const uint x_is_pad = p[3];
    const uint count = counts[expert];
    if (count == 0u) {
        return;
    }
    const uint start = poffsets[expert];
    // Same split as the static tile: two threadgroups share one expert's rows.
    const uint zstride = p[4] * 64u;
    for (uint row0 = tgid.z * 64u; row0 < count; row0 += zstride) {
    // Rows past this are padding and never read back.
    const uint valid = min(64u, count - row0);

    const uint sgid = tp >> 5u;
    const uint nwidth = 128u;
    // 136 halves per row keep every row start 16-byte aligned for half4 stores.
    const uint wstride = 136u;
    const uint kstep = 32u;
    const uint mwidth = 64u;
    const uint n0 = tgid.x * nwidth;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint steps = (cols + kstep - 1u) / kstep;
    // The expert matrices sit back to back, so one base index picks the block.
    const uint wbase = expert * rows;

    // Two weight stages first, then two activation stages.
    threadgroup half *w_tile = tile;
    threadgroup half *x_tile = tile + 2u * wstride * kstep;

    auto load = [&](uint t, uint buf) {
        const uint k0 = t * kstep;
        // Four rows by eight k per thread, so the dequantized tile leaves as half4.
        if (tp < nwidth) {
            const uint nb = (tp & 31u) * 4u;
            const uint kb = (tp >> 5u) * 8u;
            const uint word = (k0 + kb) >> 3u;
            const uint gidx = (k0 + kb) / group;
            uint wr[4] = {0u, 0u, 0u, 0u};
            float sr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float br[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                // A short tail group past the expert's rows stays zero.
                if (n0 + nb + i < rows && k0 + kb < cols) {
                    wr[i] = packed[(wbase + n0 + nb + i) * words + word];
                    sr[i] = bf16_value(scales[(wbase + n0 + nb + i) * groups + gidx]);
                    br[i] = bf16_value(biases[(wbase + n0 + nb + i) * groups + gidx]);
                }
            }
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                threadgroup half4 *dst = reinterpret_cast<threadgroup half4 *>(
                    &w_tile[buf * wstride * kstep + (kb + j) * wstride + nb]);
                dst->x = half(float((wr[0] >> (4u * j)) & 0xFu) * sr[0] + br[0]);
                dst->y = half(float((wr[1] >> (4u * j)) & 0xFu) * sr[1] + br[1]);
                dst->z = half(float((wr[2] >> (4u * j)) & 0xFu) * sr[2] + br[2]);
                dst->w = half(float((wr[3] >> (4u * j)) & 0xFu) * sr[3] + br[3]);
            }
        }
        // One row and eight consecutive k per thread, so the staged tile is half4.
        const uint mrow = tp & 63u;
        const uint kq = (tp >> 6u) * 8u;
        float4 v0 = float4(0.0f);
        float4 v1 = float4(0.0f);
        if (mrow < valid && k0 + kq < cols) {
            // The down pass reads the slot-major activation, so no token indirection.
            const uint src = x_is_pad != 0u ? start + row0 + mrow : assign[start + row0 + mrow];
            v0 = *reinterpret_cast<device const float4 *>(x + src * cols + k0 + kq);
            v1 = *reinterpret_cast<device const float4 *>(x + src * cols + k0 + kq + 4u);
            // The fused down pass applies the expert activation while it stages.
            if (p[5] != 0u) {
                const uint at = src * cols + k0 + kq;
                const float4 g0 = *reinterpret_cast<device const float4 *>(silu_gate + at);
                const float4 g1 = *reinterpret_cast<device const float4 *>(silu_gate + at + 4u);
                const float scale = slot_scale[src];
                v0.x = (g0.x / (1.0f + exp(-g0.x))) * v0.x * scale;
                v0.y = (g0.y / (1.0f + exp(-g0.y))) * v0.y * scale;
                v0.z = (g0.z / (1.0f + exp(-g0.z))) * v0.z * scale;
                v0.w = (g0.w / (1.0f + exp(-g0.w))) * v0.w * scale;
                v1.x = (g1.x / (1.0f + exp(-g1.x))) * v1.x * scale;
                v1.y = (g1.y / (1.0f + exp(-g1.y))) * v1.y * scale;
                v1.z = (g1.z / (1.0f + exp(-g1.z))) * v1.z * scale;
                v1.w = (g1.w / (1.0f + exp(-g1.w))) * v1.w * scale;
            }
        }
        half4 hv;
        hv.x = half(v0.x);
        hv.y = half(v0.y);
        hv.z = half(v0.z);
        hv.w = half(v0.w);
        *reinterpret_cast<threadgroup half4 *>(&x_tile[buf * mwidth * kstep + mrow * kstep + kq]) = hv;
        hv.x = half(v1.x);
        hv.y = half(v1.y);
        hv.z = half(v1.z);
        hv.w = half(v1.w);
        *reinterpret_cast<threadgroup half4 *>(&x_tile[buf * mwidth * kstep + mrow * kstep + kq + 4u]) = hv;
    };

    load(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Eight simdgroups cover the 64x128 tile as a 2x4 grid of 32x32 corners.
    const uint sm = (sgid & 1u) * 32u;
    const uint sn = (sgid >> 1u) * 32u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        // Issue the next stage before the multiply, so its latency hides behind the MMAs.
        if (t + 1u < steps) {
            load(t + 1u, buf ^ 1u);
        }
        const uint ks = min(kstep, cols - t * kstep);
        // A simdgroup whose 32 rows are all padding skips the multiply but still meets the barrier.
        if (row0 + sm < count) {
            for (uint kk = 0u; kk < ks; kk += 8u) {
                simdgroup_half8x8 a[4];
                simdgroup_half8x8 b[4];
                for (uint i = 0u; i < 4u; ++i) {
                    simdgroup_load(a[i], &x_tile[buf * mwidth * kstep + (sm + i * 8u) * kstep + kk], kstep);
                }
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_load(b[j], &w_tile[buf * wstride * kstep + kk * wstride + sn + j * 8u], wstride);
                }
                for (uint i = 0u; i < 4u; ++i) {
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            // The group is padded to 64 rows, so every fragment store is in range.
            simdgroup_store(
                acc[i][j],
                &y[(start + row0 + sm + i * 8u) * rows + n0 + sn + j * 8u],
                rows);
        }
    }
    }
}

// MPP 64x128 tile for wide routed MoE over slot-major half rows.
// p = [cols, group, out_rows, mode, z_tiles]
kernel void moe_gather_q4_mpp(device const uint *packed [[buffer(0)]],
                              device const ushort *scales [[buffer(1)]],
                              device const ushort *biases [[buffer(2)]],
                              device half *x [[buffer(3)]],
                              device float *y [[buffer(4)]],
                              device half *y_half [[buffer(5)]],
                              device const float *gate [[buffer(6)]],
                              device const float *slot_scale [[buffer(7)]],
                              device const uint *poffsets [[buffer(8)]],
                              device const uint *counts [[buffer(9)]],
                              constant uint *p [[buffer(10)]],
                              device const uint *tiles [[buffer(11)]],
                              device const uint *args [[buffer(12)]],
                              threadgroup half *stage [[threadgroup(0)]],
                              uint3 tgid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint cols = p[0];
    const uint group = p[1];
    const uint out_rows = p[2];
    const uint mode = p[3];
    const uint tile_idx = tgid.y;
    if (tile_idx >= args[11]) {
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (row0 >= count) {
        return;
    }
    const uint start = poffsets[expert] + row0;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint steps = cols / 32u;
    const uint wbase = expert * out_rows;
    const uint n0 = tgid.x * 128u;
    const uint sgid = tid >> 5u;
    const uint sg_m = (sgid & 1u) * 32u;
    const uint sg_n = (sgid >> 1u) * 32u;
    const uint col = tid & 127u;
    const bool live_col = n0 + col < out_rows;
    const uint w_at = (wbase + n0 + col) * words;
    const uint meta_base = (wbase + n0 + col) * groups;
    constexpr uint wstride = 32u;
    constexpr uint stage_stride = 128u * 32u;
    auto load = [&](uint t, uint buf) {
        if (tid >= 128u) {
            return;
        }
        const uint k0 = t * 32u;
        half vals[32];
        if (live_col) {
            const uint4 w = *reinterpret_cast<device const uint4 *>(packed + w_at + (k0 >> 3u));
            const uint g = k0 / group;
            const float s = bf16_value(scales[meta_base + g]);
            const float b = bf16_value(biases[meta_base + g]);
            const uint ws[4] = {w.x, w.y, w.z, w.w};
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    vals[q * 8u + j] = half(float((ws[q] >> (4u * j)) & 0xFu) * s + b);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) {
                vals[j] = half(0.0h);
            }
        }
        threadgroup half *dst = stage + buf * stage_stride + col * wstride;
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            half4 hv = half4(vals[q * 4u], vals[q * 4u + 1u], vals[q * 4u + 2u], vals[q * 4u + 3u]);
            *reinterpret_cast<threadgroup half4 *>(dst + q * 4u) = hv;
        }
    };
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto bt0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        stage, dextents<int, 2>{32, 128}, array<int, 2>{1, 32});
    auto bt1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        stage + stage_stride, dextents<int, 2>{32, 128}, array<int, 2>{1, 32});
    auto b0 = bt0.slice<32, 32>(0, int(sg_n));
    auto b1 = bt1.slice<32, 32>(0, int(sg_n));
    const uint row_base = start;
    auto at = tensor(x + ulong(row_base) * cols, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(cols)});
    auto a_first = at.slice<32, 32>(0, int(sg_m));
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }
    load(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        if (t + 1u < steps) {
            load(t + 1u, buf ^ 1u);
        }
        auto a = at.slice<32, 32>(int(t * 32u), int(sg_m));
        if (buf == 0u) {
            op.run(a, b0, acc);
        } else {
            op.run(a, b1, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = sg_m + uint(ids[1]);
        const uint col_out = n0 + sg_n + uint(ids[0]);
        const ulong o = ulong(row_base + m) * out_rows + col_out;
        if (row0 + m >= count) {
            if (mode == 1u) {
                y_half[o] = half(0.0h);
            }
            continue;
        }
        if (mode == 0u || mode == 2u) {
            y[o] = acc[i];
        } else {
            const float g = gate[o];
            const float up = acc[i];
            const float v = (g / (1.0f + exp(-g))) * up * slot_scale[row_base + m];
            y_half[o] = half(v);
        }
    }
}

// 16-row MPP tile for wide routed MoE over slot-major half rows.
// p = [cols, group, out_rows, mode]
kernel void moe_gather_q4_mpp16(device const uint *packed [[buffer(0)]],
                                device const ushort *scales [[buffer(1)]],
                                device const ushort *biases [[buffer(2)]],
                                device half *x [[buffer(3)]],
                                device float *y [[buffer(4)]],
                                device half *y_half [[buffer(5)]],
                                device const float *gate [[buffer(6)]],
                                device const float *slot_scale [[buffer(7)]],
                                device const uint *poffsets [[buffer(8)]],
                                device const uint *counts [[buffer(9)]],
                                constant uint *p [[buffer(10)]],
                                device const uint *tiles [[buffer(11)]],
                                device const uint *args [[buffer(12)]],
                                threadgroup half *stage [[threadgroup(0)]],
                                uint3 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint cols = p[0];
    const uint group = p[1];
    const uint out_rows = p[2];
    const uint mode = p[3];
    const uint half_out = p[4];
    const uint tile_idx = tgid.y;
    if (tile_idx >= args[11]) {
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (row0 >= count) {
        return;
    }
    const uint row_base = poffsets[expert] + row0;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint steps = cols / 32u;
    const uint wbase = expert * out_rows;
    const uint n0 = tgid.x * 128u;
    const uint sgid = tid >> 5u;
    const uint sg_n = sgid * 32u;
    const uint col = tid;
    const bool live_col = n0 + col < out_rows;
    const uint w_at = (wbase + n0 + col) * words;
    const uint meta_base = (wbase + n0 + col) * groups;
    constexpr uint wstride = 32u;
    constexpr uint stage_stride = 128u * 32u;
    uint4 cur_w = uint4(0u);
    float cur_s = 0.0f;
    float cur_b = 0.0f;
    auto fetch = [&](uint t) {
        const uint k0 = t * 32u;
        if (live_col) {
            cur_w = *reinterpret_cast<device const uint4 *>(packed + w_at + (k0 >> 3u));
            const uint g = k0 / group;
            cur_s = bf16_value(scales[meta_base + g]);
            cur_b = bf16_value(biases[meta_base + g]);
        }
    };
    auto decode = [&](uint buf) {
        threadgroup half *dst = stage + buf * stage_stride + col * wstride;
        if (live_col) {
            const half s2h = half(cur_s);
            const half b2h = half(cur_b);
            const half2 s2 = half2(s2h, s2h);
            const half2 b2 = half2(b2h, b2h);
            const uint ws[4] = {cur_w.x, cur_w.y, cur_w.z, cur_w.w};
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint4 p = (uint4(ws[q]) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
                const uint4 magic = uint4(p.x | 0x64006400u, p.y | 0x64006400u,
                                          p.z | 0x64006400u, p.w | 0x64006400u);
                const half2 c0 = as_type<half2>(magic.x) - half2(1024.0h);
                const half2 c1 = as_type<half2>(magic.y) - half2(1024.0h);
                const half2 c2 = as_type<half2>(magic.z) - half2(1024.0h);
                const half2 c3 = as_type<half2>(magic.w) - half2(1024.0h);
                const uint4 v = uint4(as_type<uint>(c0 * s2 + b2), as_type<uint>(c1 * s2 + b2),
                                      as_type<uint>(c2 * s2 + b2), as_type<uint>(c3 * s2 + b2));
                const uint o0 = (v.x & 0xFFFFu) | (v.y << 16u);
                const uint o1 = (v.z & 0xFFFFu) | (v.w << 16u);
                const uint o2 = (v.x >> 16u) | (v.y & 0xFFFF0000u);
                const uint o3 = (v.z >> 16u) | (v.w & 0xFFFF0000u);
                *reinterpret_cast<threadgroup uint4 *>(dst + q * 8u) = uint4(o0, o1, o2, o3);
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                *reinterpret_cast<threadgroup uint4 *>(dst + q * 8u) = uint4(0u);
            }
        }
    };
    constexpr auto desc = matmul2d_descriptor(16, 128, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto bt0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        stage, dextents<int, 2>{32, 128}, array<int, 2>{1, 32});
    auto bt1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        stage + stage_stride, dextents<int, 2>{32, 128}, array<int, 2>{1, 32});
    auto b0 = bt0.slice<32, 128>(0, 0);
    auto b1 = bt1.slice<32, 128>(0, 0);
    auto at = tensor(x + ulong(row_base) * cols, dextents<int, 2>{int(cols), 16},
                     array<int, 2>{1, int(cols)});
    auto a_first = at.slice<32, 16>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }
    fetch(0u);
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        decode(buf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1u < steps) {
            fetch(t + 1u);
        }
        auto a = at.slice<32, 16>(int(t * 32u), 0);
        if (buf == 0u) {
            op.run(a, b0, acc);
        } else {
            op.run(a, b1, acc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = uint(ids[1]);
        const uint col_out = n0 + uint(ids[0]);
        const ulong o = ulong(row_base + m) * out_rows + col_out;
        if (row0 + m >= count) {
            if (mode == 1u) {
                y_half[o] = half(0.0h);
            }
            continue;
        }
        if (mode == 0u || (mode == 2u && half_out == 0u)) {
            y[o] = acc[i];
        } else if (mode == 2u) {
            y_half[o] = half(acc[i]);
        } else {
            const float g = gate[o];
            const float up = acc[i];
            const float v = (g / (1.0f + exp(-g))) * up * slot_scale[row_base + m];
            y_half[o] = half(v);
        }
    }
}

// 32-row MPP tile for wide routed MoE over slot-major half rows.
// p = [cols, group, out_rows, mode]
kernel void moe_gather_q4_mpp32(device const uint *packed [[buffer(0)]],
                                device const ushort *scales [[buffer(1)]],
                                device const ushort *biases [[buffer(2)]],
                                device half *x [[buffer(3)]],
                                device float *y [[buffer(4)]],
                                device half *y_half [[buffer(5)]],
                                device const float *gate [[buffer(6)]],
                                device const float *slot_scale [[buffer(7)]],
                                device const uint *poffsets [[buffer(8)]],
                                device const uint *counts [[buffer(9)]],
                                constant uint *p [[buffer(10)]],
                                device const uint *tiles [[buffer(11)]],
                                device const uint *args [[buffer(12)]],
                                threadgroup half *stage [[threadgroup(0)]],
                                uint3 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint cols = p[0];
    const uint group = p[1];
    const uint out_rows = p[2];
    const uint mode = p[3];
    const uint half_out = p[4];
    const uint tile_idx = tgid.y;
    if (tile_idx >= args[11]) {
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (row0 >= count) {
        return;
    }
    const uint row_base = poffsets[expert] + row0;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint steps = cols / 32u;
    const uint wbase = expert * out_rows;
    const uint n0 = tgid.x * 128u;
    const uint sgid = tid >> 5u;
    const uint sg_n = sgid * 32u;
    const uint col = tid;
    const bool live_col = n0 + col < out_rows;
    const uint w_at = (wbase + n0 + col) * words;
    const uint meta_base = (wbase + n0 + col) * groups;
    constexpr uint wstride = 32u;
    constexpr uint stage_stride = 128u * 32u;
    uint4 cur_w = uint4(0u);
    float cur_s = 0.0f;
    float cur_b = 0.0f;
    auto fetch = [&](uint t) {
        const uint k0 = t * 32u;
        if (live_col) {
            cur_w = *reinterpret_cast<device const uint4 *>(packed + w_at + (k0 >> 3u));
            const uint g = k0 / group;
            cur_s = bf16_value(scales[meta_base + g]);
            cur_b = bf16_value(biases[meta_base + g]);
        }
    };
    auto decode = [&](uint buf) {
        threadgroup half *dst = stage + buf * stage_stride + col * wstride;
        if (live_col) {
            const half s2h = half(cur_s);
            const half b2h = half(cur_b);
            const half2 s2 = half2(s2h, s2h);
            const half2 b2 = half2(b2h, b2h);
            const uint ws[4] = {cur_w.x, cur_w.y, cur_w.z, cur_w.w};
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint4 p = (uint4(ws[q]) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
                const uint4 magic = uint4(p.x | 0x64006400u, p.y | 0x64006400u,
                                          p.z | 0x64006400u, p.w | 0x64006400u);
                const half2 c0 = as_type<half2>(magic.x) - half2(1024.0h);
                const half2 c1 = as_type<half2>(magic.y) - half2(1024.0h);
                const half2 c2 = as_type<half2>(magic.z) - half2(1024.0h);
                const half2 c3 = as_type<half2>(magic.w) - half2(1024.0h);
                const uint4 v = uint4(as_type<uint>(c0 * s2 + b2), as_type<uint>(c1 * s2 + b2),
                                      as_type<uint>(c2 * s2 + b2), as_type<uint>(c3 * s2 + b2));
                const uint o0 = (v.x & 0xFFFFu) | (v.y << 16u);
                const uint o1 = (v.z & 0xFFFFu) | (v.w << 16u);
                const uint o2 = (v.x >> 16u) | (v.y & 0xFFFF0000u);
                const uint o3 = (v.z >> 16u) | (v.w & 0xFFFF0000u);
                *reinterpret_cast<threadgroup uint4 *>(dst + q * 8u) = uint4(o0, o1, o2, o3);
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                *reinterpret_cast<threadgroup uint4 *>(dst + q * 8u) = uint4(0u);
            }
        }
    };
    constexpr auto desc = matmul2d_descriptor(32, 128, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto bt0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        stage, dextents<int, 2>{32, 128}, array<int, 2>{1, 32});
    auto bt1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        stage + stage_stride, dextents<int, 2>{32, 128}, array<int, 2>{1, 32});
    auto b0 = bt0.slice<32, 128>(0, 0);
    auto b1 = bt1.slice<32, 128>(0, 0);
    auto at = tensor(x + ulong(row_base) * cols, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(cols)});
    auto a_first = at.slice<32, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }
    fetch(0u);
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        decode(buf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1u < steps) {
            fetch(t + 1u);
        }
        auto a = at.slice<32, 32>(int(t * 32u), 0);
        if (buf == 0u) {
            op.run(a, b0, acc);
        } else {
            op.run(a, b1, acc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = uint(ids[1]);
        const uint col_out = n0 + uint(ids[0]);
        const ulong o = ulong(row_base + m) * out_rows + col_out;
        if (row0 + m >= count) {
            if (mode == 1u) {
                y_half[o] = half(0.0h);
            }
            continue;
        }
        if (mode == 0u || (mode == 2u && half_out == 0u)) {
            y[o] = acc[i];
        } else if (mode == 2u) {
            y_half[o] = half(acc[i]);
        } else {
            const float g = gate[o];
            const float up = acc[i];
            const float v = (g / (1.0f + exp(-g))) * up * slot_scale[row_base + m];
            y_half[o] = half(v);
        }
    }
}

// 64-row MPP tile for wide routed MoE over slot-major half rows.
// p = [cols, group, out_rows, mode]
kernel void moe_gather_q4_mpp64(device const uint *packed [[buffer(0)]],
                                device const ushort *scales [[buffer(1)]],
                                device const ushort *biases [[buffer(2)]],
                                device half *x [[buffer(3)]],
                                device float *y [[buffer(4)]],
                                device half *y_half [[buffer(5)]],
                                device const float *gate [[buffer(6)]],
                                device const float *slot_scale [[buffer(7)]],
                                device const uint *poffsets [[buffer(8)]],
                                device const uint *counts [[buffer(9)]],
                                constant uint *p [[buffer(10)]],
                                device const uint *tiles [[buffer(11)]],
                                device const uint *args [[buffer(12)]],
                                threadgroup half *stage [[threadgroup(0)]],
                                uint3 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint cols = p[0];
    const uint group = p[1];
    const uint out_rows = p[2];
    const uint mode = p[3];
    const uint half_out = p[4];
    const uint tile_idx = tgid.y;
    if (tile_idx >= args[11]) {
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (row0 >= count) {
        return;
    }
    const uint row_base = poffsets[expert] + row0;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint steps = cols / 32u;
    const uint wbase = expert * out_rows;
    const uint n0 = tgid.x * 128u;
    const uint sgid = tid >> 5u;
    const uint sg_n = sgid * 32u;
    const uint col = tid;
    const bool live_col = n0 + col < out_rows;
    const uint w_at = (wbase + n0 + col) * words;
    const uint meta_base = (wbase + n0 + col) * groups;
    constexpr uint wstride = 32u;
    constexpr uint stage_stride = 128u * 32u;
    uint4 cur_w = uint4(0u);
    float cur_s = 0.0f;
    float cur_b = 0.0f;
    auto fetch = [&](uint t) {
        const uint k0 = t * 32u;
        if (live_col) {
            cur_w = *reinterpret_cast<device const uint4 *>(packed + w_at + (k0 >> 3u));
            const uint g = k0 / group;
            cur_s = bf16_value(scales[meta_base + g]);
            cur_b = bf16_value(biases[meta_base + g]);
        }
    };
    auto decode = [&](uint buf) {
        threadgroup half *dst = stage + buf * stage_stride + col * wstride;
        if (live_col) {
            const half s2h = half(cur_s);
            const half b2h = half(cur_b);
            const half2 s2 = half2(s2h, s2h);
            const half2 b2 = half2(b2h, b2h);
            const uint ws[4] = {cur_w.x, cur_w.y, cur_w.z, cur_w.w};
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint4 p = (uint4(ws[q]) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
                const uint4 magic = uint4(p.x | 0x64006400u, p.y | 0x64006400u,
                                          p.z | 0x64006400u, p.w | 0x64006400u);
                const half2 c0 = as_type<half2>(magic.x) - half2(1024.0h);
                const half2 c1 = as_type<half2>(magic.y) - half2(1024.0h);
                const half2 c2 = as_type<half2>(magic.z) - half2(1024.0h);
                const half2 c3 = as_type<half2>(magic.w) - half2(1024.0h);
                const uint4 v = uint4(as_type<uint>(c0 * s2 + b2), as_type<uint>(c1 * s2 + b2),
                                      as_type<uint>(c2 * s2 + b2), as_type<uint>(c3 * s2 + b2));
                const uint o0 = (v.x & 0xFFFFu) | (v.y << 16u);
                const uint o1 = (v.z & 0xFFFFu) | (v.w << 16u);
                const uint o2 = (v.x >> 16u) | (v.y & 0xFFFF0000u);
                const uint o3 = (v.z >> 16u) | (v.w & 0xFFFF0000u);
                *reinterpret_cast<threadgroup uint4 *>(dst + q * 8u) = uint4(o0, o1, o2, o3);
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                *reinterpret_cast<threadgroup uint4 *>(dst + q * 8u) = uint4(0u);
            }
        }
    };
    constexpr auto desc = matmul2d_descriptor(64, 128, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto bt0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        stage, dextents<int, 2>{32, 128}, array<int, 2>{1, 32});
    auto bt1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        stage + stage_stride, dextents<int, 2>{32, 128}, array<int, 2>{1, 32});
    auto b0 = bt0.slice<32, 128>(0, 0);
    auto b1 = bt1.slice<32, 128>(0, 0);
    auto at = tensor(x + ulong(row_base) * cols, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(cols)});
    auto a_first = at.slice<32, 64>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }
    fetch(0u);
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        decode(buf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1u < steps) {
            fetch(t + 1u);
        }
        auto a = at.slice<32, 64>(int(t * 32u), 0);
        if (buf == 0u) {
            op.run(a, b0, acc);
        } else {
            op.run(a, b1, acc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = uint(ids[1]);
        const uint col_out = n0 + uint(ids[0]);
        const ulong o = ulong(row_base + m) * out_rows + col_out;
        if (row0 + m >= count) {
            if (mode == 1u) {
                y_half[o] = half(0.0h);
            }
            continue;
        }
        if (mode == 0u || (mode == 2u && half_out == 0u)) {
            y[o] = acc[i];
        } else if (mode == 2u) {
            y_half[o] = half(acc[i]);
        } else {
            const float g = gate[o];
            const float up = acc[i];
            const float v = (g / (1.0f + exp(-g))) * up * slot_scale[row_base + m];
            y_half[o] = half(v);
        }
    }
}

// Dequantizes routed expert rows into a half matrix for the global-weight tile.
// p = [cols, group, total_rows]
kernel void moe_dequant_half(device const uint *packed [[buffer(0)]],
                             device const ushort *scales [[buffer(1)]],
                             device const ushort *biases [[buffer(2)]],
                             device half *out [[buffer(3)]],
                             constant uint *p [[buffer(4)]],
                             uint tid [[thread_position_in_grid]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint total = p[2];
    const uint chunks = cols >> 5u;
    const ulong total_chunks = ulong(total) * chunks;
    if (tid >= total_chunks) {
        return;
    }
    const uint row = tid / chunks;
    const uint c = tid - row * chunks;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint k0 = c * 32u;
    const uint4 w = *reinterpret_cast<device const uint4 *>(packed + ulong(row) * words + (k0 >> 3u));
    const uint g = k0 / group;
    const float s = bf16_value(scales[ulong(row) * groups + g]);
    const float b = bf16_value(biases[ulong(row) * groups + g]);
    const uint ws[4] = {w.x, w.y, w.z, w.w};
    threadgroup half *unused = nullptr;
    (void)unused;
    device half *dst = out + ulong(row) * cols + k0;
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        half vals[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            vals[j] = half(float((ws[q] >> (4u * j)) & 0xFu) * s + b);
        }
        *reinterpret_cast<device half4 *>(dst + q * 8u) = half4(vals[0], vals[1], vals[2], vals[3]);
        *reinterpret_cast<device half4 *>(dst + q * 8u + 4u) = half4(vals[4], vals[5], vals[6], vals[7]);
    }
}

// 32x32 MPP tile over pre-dequantized expert weights.
// p = [cols, out_rows, mode]
kernel void moe_tile_half(device half *w [[buffer(0)]],
                          device half *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          device half *y_half [[buffer(3)]],
                          device const float *gate [[buffer(4)]],
                          device const float *slot_scale [[buffer(5)]],
                          device const uint *poffsets [[buffer(6)]],
                          device const uint *counts [[buffer(7)]],
                          device const uint *tiles [[buffer(8)]],
                          device const uint *args [[buffer(9)]],
                          constant uint *p [[buffer(10)]],
                          uint3 tgid [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    const uint cols = p[0];
    const uint out_rows = p[1];
    const uint mode = p[2];
    const uint tile_idx = tgid.y;
    if (tile_idx >= args[11]) {
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = (tile >> 8u) + tgid.z * 32u;
    const uint count = counts[expert];
    if (row0 >= count) {
        return;
    }
    const uint col0 = tgid.x * 32u;
    const uint row_base = poffsets[expert] + row0;
    auto at = tensor(x + ulong(row_base) * cols, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(cols)});
    auto bt = tensor(w + ulong(expert * out_rows + col0) * cols,
                     dextents<int, 2>{int(cols), 32}, array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = at.slice<32, 32>(0, 0);
    auto b0 = bt.slice<32, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }
    for (uint k0 = 0u; k0 < cols; k0 += 32u) {
        auto a = at.slice<32, 32>(int(k0), 0);
        auto b = bt.slice<32, 32>(int(k0), 0);
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = uint(ids[1]);
        const uint col_out = col0 + uint(ids[0]);
        const ulong o = ulong(row_base + m) * out_rows + col_out;
        if (row0 + m >= count) {
            if (mode == 1u) {
                y_half[o] = half(0.0h);
            }
            continue;
        }
        if (mode == 0u || mode == 2u) {
            y[o] = acc[i];
        } else {
            const float g = gate[o];
            const float up = acc[i];
            const float v = (g / (1.0f + exp(-g))) * up * slot_scale[row_base + m];
            y_half[o] = half(v);
        }
    }
}

// ---------------------------------------------------------------------------
// Chunk-wide helpers: every kernel below works on `rows` token rows at once,
// so one weight read feeds the whole prefill chunk.
// ---------------------------------------------------------------------------

// Root-mean-square norm over `copies` slices of one token row.
// p = [group, eps bits, copies, rows, do_add]
kernel void rmsnorm_rows(device float *x [[buffer(0)]],
                         device const float *w [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         device half *out_h [[buffer(3)]],
                         device const float *residual [[buffer(4)]],
                         device const float *inject [[buffer(6)]],
                         device const uint *p [[buffer(7)]],
                         uint tgid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lsize [[threads_per_threadgroup]]) {
    threadgroup float shared[8];
    const uint group = p[0];
    const float eps = as_type<float>(p[1]);
    const uint copies = p[2];
    const uint rows = p[3];
    const uint do_add = p[4];
    const uint half_out = p[5];
    const uint row = tgid;
    if (row >= rows) {
        return;
    }
    const uint quads = group >> 2;
    device const float4 *res4 = reinterpret_cast<device const float4 *>(residual + row * group);
    float4 res[2];
    if (do_add != 0u) {
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint i = tid + r * lsize;
            if (i < quads) {
                res[r] = res4[i];
            }
        }
    }
    for (uint copy = 0u; copy < copies; ++copy) {
        device float4 *x4 = reinterpret_cast<device float4 *>(x + (row * copies + copy) * group);
        device const float4 *w4 = reinterpret_cast<device const float4 *>(w + copy * group);
        device float4 *out4 = reinterpret_cast<device float4 *>(out + (row * copies + copy) * group);
        device half4 *out_h4 = reinterpret_cast<device half4 *>(out_h + (row * copies + copy) * group);
        const float coef = do_add != 0u ? inject[row * copies + copy] : 0.0f;
        float4 saved[2];
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint i = tid + r * lsize;
            if (i < quads) {
                float4 value = x4[i];
                if (do_add != 0u) {
                    value += res[r] * coef;
                }
                saved[r] = value;
                acc += value * value;
            }
        }
        float sum = acc.x + acc.y + acc.z + acc.w;
        const float scale = rsqrt(group_sum(sum, shared, tid, lsize) / float(group) + eps);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint i = tid + r * lsize;
            if (i < quads) {
                if (do_add != 0u) {
                    x4[i] = saved[r];
                }
                const float4 value = saved[r] * scale * w4[i];
                if (half_out != 0u) {
                    out_h4[i] = half4(half(value.x), half(value.y), half(value.z), half(value.w));
                } else {
                    out4[i] = value;
                }
            }
        }
    }
}

// Splits the 260 hyper rows into the silu gate and the injection scales.
// p = [rows, ld, lowrank, hc]
kernel void hyper_post(device const float *down [[buffer(0)]],
                       device float *up [[buffer(1)]],
                       device float *inject [[buffer(2)]],
                       device const uint *p [[buffer(3)]],
                       device half *up_h [[buffer(4)]],
                       uint tgid [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint ld = p[1];
    const uint lowrank = p[2];
    const uint hc = p[3];
    const uint inject_rows = p[4];
    const uint half_out = p[5];
    const uint chunks = (lowrank + inject_rows + 127u) / 128u;
    const uint row = tgid / chunks;
    const uint chunk = tgid - row * chunks;
    if (row >= rows) {
        return;
    }
    const uint at = chunk * 128u + tid;
    if (at >= lowrank + inject_rows) {
        return;
    }
    const float value = down[row * ld + at] * (1.0f / float(hc));
    if (at < lowrank) {
        const float gate = value / (1.0f + exp(-value));
        up[row * lowrank + at] = gate;
        if (half_out != 0u) {
            up_h[row * lowrank + at] = half(gate);
        }
    } else {
        inject[row * hc + (at - lowrank)] = 2.0f / (1.0f + exp(-value));
    }
}

// Mean over the hyper copies of `sigmoid(up) * normed`, one output element each.
// p = [rows, hidden, hc]
kernel void hyper_mix(device const float *up [[buffer(0)]],
                      device const float *normed [[buffer(1)]],
                      device float *out [[buffer(2)]],
                      device half *out_half [[buffer(3)]],
                      device const uint *p [[buffer(4)]],
                      uint tgid [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint hidden = p[1];
    const uint hc = p[2];
    const uint at = tgid * 256u + tid;
    const uint row = at / hidden;
    const uint index = at - row * hidden;
    if (row >= rows) {
        return;
    }
    const uint wide = row * hc * hidden;
    float sum = 0.0f;
    for (uint copy = 0u; copy < hc; ++copy) {
        const uint slot = wide + copy * hidden + index;
        sum += (1.0f / (1.0f + exp(-up[slot]))) * normed[slot];
    }
    const float value = sum * (1.0f / float(hc));
    out[row * hidden + index] = value;
    out_half[row * hidden + index] = half(value);
}

// Grouped norm with a sigmoid gate over every row of the chunk.
// p = [value_dim, eps bits]
kernel void gated_norm_rows(device const float *x [[buffer(0)]],
                            device const float *z [[buffer(1)]],
                            device const float *w [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            device half *out_h [[buffer(4)]],
                            device const uint *p [[buffer(7)]],
                            uint tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lsize [[threads_per_threadgroup]]) {
    threadgroup float shared[8];
    const uint group = p[0];
    const float eps = as_type<float>(p[1]);
    const uint base = tgid * group;
    float sum = 0.0f;
    for (uint index = tid; index < group; index += lsize) {
        const float value = x[base + index];
        sum += value * value;
    }
    const float scale = rsqrt(group_sum(sum, shared, tid, lsize) / float(group) + eps);
    for (uint index = tid; index < group; index += lsize) {
        const float value = x[base + index] * scale * w[index];
        const float gated = value * (1.0f / (1.0f + exp(-z[base + index])));
        out[base + index] = gated;
        out_h[base + index] = half(gated);
    }
}

// Gated norm that also writes the tiled table for the output projection.
inline uint gated_xt_offset(uint j, uint kp, uint m) {
    return (((j >> 2u) * 8u + kp) * 4u + (m >> 1u)) * 8u + (j & 3u) * 2u + (m & 1u);
}

inline uint2 gated_klogical(uint k) {
    const uint q = k >> 5u;
    const uint h = (k >> 4u) & 1u;
    const uint a = (k >> 2u) & 3u;
    const uint b = (k >> 1u) & 1u;
    const uint e = k & 1u;
    return uint2(4u * q + 2u * h + b, 2u * a + e);
}

// p = [group, eps bits, rows, width, value_heads]
kernel void gated_norm_prepare_rows(device const float *x [[buffer(0)]],
                                    device const float *z [[buffer(1)]],
                                    device const float *w [[buffer(2)]],
                                    device float *table [[buffer(3)]],
                                    device float *sums [[buffer(4)]],
                                    device const uint *p [[buffer(5)]],
                                    uint tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lsize [[threads_per_threadgroup]]) {
    threadgroup float shared[8];
    threadgroup float gated_sh[128];
    const uint group = p[0];
    const float eps = as_type<float>(p[1]);
    const uint rows = p[2];
    const uint width = p[3];
    const uint heads = p[4];
    const uint base = tgid * group;
    float sum = 0.0f;
    for (uint index = tid; index < group; index += lsize) {
        const float value = x[base + index];
        sum += value * value;
    }
    const float scale = rsqrt(group_sum(sum, shared, tid, lsize) / float(group) + eps);
    for (uint index = tid; index < group; index += lsize) {
        const float value = x[base + index] * scale * w[index];
        gated_sh[index] = value * (1.0f / (1.0f + exp(-z[base + index])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint span0 = head * (group >> 6u);
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    if (warp < (group >> 6u)) {
        const uint span = span0 + warp;
        const float a = gated_sh[warp * 64u + 2u * lane];
        const float b = gated_sh[warp * 64u + 2u * lane + 1u];
        const uint2 l = gated_klogical(2u * lane);
        table[span * 512u + gated_xt_offset(l.x, l.y, row)] = a;
        table[span * 512u + gated_xt_offset(l.x, l.y + 1u, row)] = b;
        float s = a + b;
        s += simd_shuffle_xor(s, 1u);
        s += simd_shuffle_xor(s, 2u);
        s += simd_shuffle_xor(s, 4u);
        if ((lane & 7u) == 0u) {
            sums[(span * 4u + lane / 8u) * 8u + row] = -160.0f * s;
        }
        const float s32 = s + simd_shuffle_xor(s, 8u);
        if ((lane & 15u) == 0u) {
            sums[(width / 16u) * 8u + (span * 2u + lane / 16u) * 8u + row] = s32;
        }
    }
}

// F32 router logits for every row: w is [experts][cols], x is [rows][x_ld].
// p = [cols, experts, rows, x_ld]
// Batched router dot on the tensor pipe: 32 rows by 64 experts per simdgroup.
kernel void router_mpp_rows(device float *w [[buffer(0)]],
                            device float *x [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant uint *p [[buffer(3)]],
                            uint3 tgid [[threadgroup_position_in_grid]],
                            uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint cols = p[0];
    const uint experts = p[1];
    const uint rows = p[2];
    const uint x_ld = p[3];
    const uint sgid = tp >> 5u;
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 16u;
    constexpr auto desc = matmul2d_descriptor(32, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), 32}, array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + n0 * cols, dextents<int, 2>{int(cols), 16}, array<int, 2>{1, int(cols)});
    auto a0 = at.slice<64, 32>(0, 0);
    auto b0 = bt.slice<64, 16>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    for (uint k0 = 0u; k0 < cols; k0 += 64u) {
        auto a = at.slice<64, 32>(int(k0), 0);
        auto b = bt.slice<64, 16>(int(k0), 0);
        op.run(a, b, acc);
    }
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < rows && n < experts) {
            y[m * experts + n] = acc[i];
        }
    }
}

// Up to eight rows share every router weight row, all warps on two experts.
// p = [cols, experts, rows, x_ld]
kernel void router_rows_multi(device const float *w [[buffer(0)]],
                              device const float *x [[buffer(1)]],
                              device float *y [[buffer(2)]],
                              constant uint *p [[buffer(3)]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint experts = p[1];
    const uint rows = p[2];
    const uint x_ld = p[3];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint expert0 = tgid * 2u;
    if (expert0 >= experts) return;
    const bool second = expert0 + 1u < experts;
    const uint quads = cols >> 2u;
    device const float4 *w0 = reinterpret_cast<device const float4 *>(w + ulong(expert0) * cols);
    device const float4 *w1 = second
        ? reinterpret_cast<device const float4 *>(w + ulong(expert0 + 1u) * cols)
        : w0;
    device const float4 *xrow[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        xrow[r] = reinterpret_cast<device const float4 *>(x + ulong(r) * x_ld);
    }
    float acc0[8];
    float acc1[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }
    if (rows == 8u) {
        for (uint base = 0u; base < quads; base += 256u) {
            const uint i = base + warp * 32u + lane;
            if (i >= quads) break;
            const float4 v0 = w0[i];
            const float4 v1 = w1[i];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const float4 xv = xrow[r][i];
                acc0[r] += v0.x * xv.x + v0.y * xv.y + v0.z * xv.z + v0.w * xv.w;
                acc1[r] += v1.x * xv.x + v1.y * xv.y + v1.z * xv.z + v1.w * xv.w;
            }
        }
    } else {
        for (uint base = 0u; base < quads; base += 256u) {
            const uint i = base + warp * 32u + lane;
            if (i >= quads) break;
            const float4 v0 = w0[i];
            const float4 v1 = w1[i];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                if (r >= rows) break;
                const float4 xv = xrow[r][i];
                acc0[r] += v0.x * xv.x + v0.y * xv.y + v0.z * xv.z + v0.w * xv.w;
                acc1[r] += v1.x * xv.x + v1.y * xv.y + v1.z * xv.z + v1.w * xv.w;
            }
        }
    }
    threadgroup float partial[2][8][8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        if (r >= rows) break;
        const float t0 = simd_sum(acc0[r]);
        const float t1 = simd_sum(acc1[r]);
        if (lane == 0u) {
            partial[0][warp][r] = t0;
            partial[1][warp][r] = t1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint e = tid >> 3u;
        const uint r = tid & 7u;
        const uint expert = expert0 + e;
        if (r < rows && expert < experts) {
            float total = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 8u; ++w) total += partial[e][w][r];
            y[ulong(r) * experts + expert] = total;
        }
    }
}

kernel void router_rows(device const float *w [[buffer(0)]],
                        device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        device const uint *p [[buffer(3)]],
                        uint tgid [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint experts = p[1];
    const uint rows = p[2];
    const uint x_ld = p[3];
    const uint row = tgid;
    if (row >= rows) {
        return;
    }
    const uint quads = cols >> 2;
    const device float4 *x4 = reinterpret_cast<const device float4 *>(x + row * x_ld);
    // Two experts per thread keeps the weight read wide and the loop short.
    for (uint slot = tid; slot < experts; slot += 128u) {
        const device float4 *w4 = reinterpret_cast<const device float4 *>(w + slot * cols);
        float4 acc = float4(0.0f);
        for (uint i = 0; i < quads; ++i) {
            acc += w4[i] * x4[i];
        }
        y[row * experts + slot] = acc.x + acc.y + acc.z + acc.w;
    }
}

// One 4-bit gate row per token row, for the shared-expert scale.
// p = [cols, group, rows, x_ld]
kernel void shared_logit_rows(device const uint *packed [[buffer(0)]],
                              device const ushort *scales [[buffer(1)]],
                              device const ushort *biases [[buffer(2)]],
                              device const float *x [[buffer(3)]],
                              device float *y [[buffer(4)]],
                              device const uint *p [[buffer(5)]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint x_ld = p[3];
    const uint row = tgid;
    if (row >= rows) {
        return;
    }
    const uint words = cols >> 3;
    const uint words_per_group = group >> 3;
    const uint nblocks = words >> 2;
    device const uint4 *wrow = reinterpret_cast<device const uint4 *>(packed);
    float acc = q4_span(wrow, scales, biases, x + row * x_ld, tid, 32u, nblocks, words_per_group);
    acc = simd_sum(acc);
    if (tid == 0u) {
        y[row] = acc;
    }
}

// One logits row per token row: a warp owns one vocab row and strides K.
// p = [cols, group, rows, batch, x_ld, ld, vgroups]
kernel void head_rows(device const uint *packed [[buffer(0)]],
                      device const ushort *scales [[buffer(1)]],
                      device const ushort *biases [[buffer(2)]],
                      device const float *x [[buffer(3)]],
                      device float *y [[buffer(4)]],
                      device const uint *p [[buffer(5)]],
                      uint tgid [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint batch = p[3];
    const uint x_ld = p[4];
    const uint ld = p[5];
    const uint vgroups = p[6];
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint words_per_group = group >> 3;
    const uint nblocks = words >> 2;
    // Eight warps cover eight vocab rows of one token row.
    const uint lane = tid & 31u;
    const uint row = tgid / vgroups;
    const uint v = (tgid - row * vgroups) * 8u + (tid >> 5);
    if (v >= rows || row >= batch) {
        return;
    }
    // Rows sit nblocks apart in the packed buffer, not words apart.
    device const uint4 *wrow = reinterpret_cast<device const uint4 *>(packed) + v * nblocks;
    const device ushort *srow = scales + v * groups;
    const device ushort *brow = biases + v * groups;
    const device float *xv = x + row * x_ld;
    // Four blocks in flight per lane, spaced one lane stride apart.
    float acc = 0.0f;
    uint at = lane;
    for (; at + 3u * 32u < nblocks; at += 4u * 32u) {
        acc += q4_block(wrow, srow, brow, xv, at, words_per_group);
        acc += q4_block(wrow, srow, brow, xv, at + 32u, words_per_group);
        acc += q4_block(wrow, srow, brow, xv, at + 64u, words_per_group);
        acc += q4_block(wrow, srow, brow, xv, at + 96u, words_per_group);
    }
    for (; at < nblocks; at += 32u) {
        acc += q4_block(wrow, srow, brow, xv, at, words_per_group);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[row * ld + v] = acc;
    }
}
// Same head, but eight token rows share one weight read.
// p = [cols, group, rows, batch, x_ld, ld, vgroups]
kernel void head_rows8(device const uint *packed [[buffer(0)]],
                       device const ushort *scales [[buffer(1)]],
                       device const ushort *biases [[buffer(2)]],
                       device const float *x [[buffer(3)]],
                       device float *y [[buffer(4)]],
                       device const uint *p [[buffer(5)]],
                       uint tgid [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint batch = p[3];
    const uint x_ld = p[4];
    const uint ld = p[5];
    const uint vgroups = p[6];
    const uint words_per_group = group >> 3;
    const uint nblocks = (cols >> 3) >> 2;
    const uint lane = tid & 31u;
    // One threadgroup covers eight token rows and eight vocab rows.
    const uint mb = tgid / vgroups;
    const uint v = (tgid - mb * vgroups) * 8u + (tid >> 5);
    const uint m0 = mb * 8u;
    if (v >= rows || m0 >= batch) {
        return;
    }
    const uint groups = cols / group;
    device const uint4 *wrow = reinterpret_cast<device const uint4 *>(packed) + v * nblocks;
    const device ushort *srow = scales + v * groups;
    const device ushort *brow = biases + v * groups;
    const uint nrows = min(8u, batch - m0);
    float acc[8];
    for (uint r = 0; r < 8u; ++r) {
        acc[r] = 0.0f;
    }
    // One block at a time, four in flight while the tail lasts.
    auto do_block = [&](uint idx) {
        const uint4 block = wrow[idx];
        const uint g = (idx << 2) / words_per_group;
        const float scale = bf16_value(srow[g]);
        const float bias = bf16_value(brow[g]);
        const uint base = idx << 5;
        // Dequantise the block once, then hit every token row with it.
        for (uint b = 0; b < 4u; ++b) {
            const uint word = block[b];
            float wv[8];
            for (uint q = 0; q < 8u; ++q) {
                wv[q] = float((word >> (4u * q)) & 0xFu) * scale + bias;
            }
            for (uint r = 0; r < nrows; ++r) {
                device const float *xr = x + (m0 + r) * x_ld + base + (b << 3);
                float part8 = 0.0f;
                for (uint q = 0; q < 8u; ++q) {
                    part8 += wv[q] * xr[q];
                }
                acc[r] += part8;
            }
        }
    };
    uint at = lane;
    for (; at + 3u * 32u < nblocks; at += 4u * 32u) {
        do_block(at);
        do_block(at + 32u);
        do_block(at + 64u);
        do_block(at + 96u);
    }
    for (; at < nblocks; at += 32u) {
        do_block(at);
    }
    for (uint r = 0; r < nrows; ++r) {
        const float total = simd_sum(acc[r]);
        if (lane == 0u) {
            y[(m0 + r) * ld + v] = total;
        }
    }
}


// Top-8 of the router logits with a renormalized softmax, one row per block.
// p = [experts, top_k, rows]
kernel void router_topk(device const float *logits [[buffer(0)]],
                        device uint *chosen [[buffer(1)]],
                        device float *wts [[buffer(2)]],
                        device const float *shared_logit [[buffer(3)]],
                        device float *shared_scale [[buffer(4)]],
                        device const uint *p [[buffer(5)]],
                        uint tgid [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[0];
    const uint top_k = p[1];
    const uint rows = p[2];
    const uint row = tgid;
    if (row >= rows) {
        return;
    }
    device const float *src = logits + row * experts;
    // One mask per lane group, built from the same winners on every lane.
    uint used[8];
    for (uint i = 0; i < 8u; ++i) {
        used[i] = 0u;
    }
    uint picked[8];
    for (uint k = 0; k < top_k; ++k) {
        float best = -1e30f;
        uint best_at = 0xFFFFFFFFu;
        // Lane sweeps every 32nd expert, ties go to the lower index.
        for (uint slot = tid; slot < experts; slot += 32u) {
            if ((used[slot >> 5] & (1u << (slot & 31u))) != 0u) {
                continue;
            }
            const float value = src[slot];
            if (value > best || (value == best && slot < best_at)) {
                best = value;
                best_at = slot;
            }
        }
        // Pairwise fold keeps the value and index together.
        for (uint step = 16u; step >= 1u; step >>= 1u) {
            const float other = simd_shuffle_xor(best, step);
            const uint other_at = simd_shuffle_xor(best_at, step);
            if (other > best || (other == best && other_at < best_at)) {
                best = other;
                best_at = other_at;
            }
            if (step == 1u) {
                break;
            }
        }
        const uint winner = simd_shuffle(best_at, 0u);
        used[winner >> 5] |= 1u << (winner & 31u);
        picked[k] = winner;
    }
    if (tid < top_k) {
        chosen[row * top_k + tid] = picked[tid];
    }
    if (tid == 0u) {
        float maximum = -1e30f;
        for (uint k = 0; k < top_k; ++k) {
            maximum = max(maximum, src[picked[k]]);
        }
        float total = 0.0f;
        for (uint k = 0; k < top_k; ++k) {
            total += exp(src[picked[k]] - maximum);
        }
        for (uint k = 0; k < top_k; ++k) {
            wts[row * top_k + k] = exp(src[picked[k]] - maximum) / total;
        }
        shared_scale[row] = 1.0f / (1.0f + exp(-shared_logit[row]));
    }
}

// Silu gate times the up projection, with an optional per-row scale.
// p = [count, width, scaled]
kernel void swiglu_rows(device const float *gate [[buffer(0)]],
                        device const float *up [[buffer(1)]],
                        device const float *scale [[buffer(2)]],
                        device float *out [[buffer(3)]],
                        device const uint *p [[buffer(4)]],
                        uint tgid [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint count = p[0];
    const uint width = p[1];
    const uint scaled = p[2];
    const uint at = tgid * 256u + tid;
    const uint row = at / width;
    const uint index = at - row * width;
    if (row >= count) {
        return;
    }
    const float g = gate[row * width + index];
    const float factor = scaled != 0u ? scale[row] : 1.0f;
    const float value = (g / (1.0f + exp(-g))) * up[row * width + index] * factor;
    out[row * width + index] = value;
}

// Zeroes a u32 array, used for the expert counters before each layer.
kernel void zero_u32(device uint *dst [[buffer(0)]],
                     constant uint &count [[buffer(1)]],
                     uint tid [[thread_position_in_grid]]) {
    if (tid < count) {
        dst[tid] = 0u;
    }
}

// One atomic bump per routed pair, so the prefix sum sees every assignment.
// p = [rows, top_k]
kernel void moe_count(device const uint *chosen [[buffer(0)]],
                      device uint *counts [[buffer(1)]],
                      device const uint *p [[buffer(2)]],
                      uint tid [[thread_position_in_grid]]) {
    const uint rows = p[0];
    const uint top_k = p[1];
    if (tid >= rows * top_k) {
        return;
    }
    atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(counts + chosen[tid]), 1u, memory_order_relaxed);
}

// Exact and 16-padded expert bases, then the cursor the scatter bumps.
// p = [experts, pad]
kernel void moe_prefix(device const uint *counts [[buffer(0)]],
                       device uint *offsets [[buffer(1)]],
                       device uint *padded [[buffer(2)]],
                       device uint *cursor [[buffer(3)]],
                       device const uint *p [[buffer(4)]],
                       device uint *tiles [[buffer(5)]],
                       device uint *args [[buffer(6)]],
                       device uint *chain [[buffer(7)]],
                       uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[0];
    const uint pad = p[1];
    const uint xtiles_gate = p[2];
    const uint xtiles_down = p[3];
    threadgroup uint warp_exact[8];
    threadgroup uint warp_wide[8];
    threadgroup uint warp_tile[8];
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    uint count = 0u;
    uint e = 0u;
    uint w = 0u;
    uint tp = 0u;
    if (tid < experts) {
        count = counts[tid];
        e = count;
        w = ((count + pad - 1u) / pad) * pad;
        tp = (count + pad - 1u) / pad;
    }
    // Warp-level inclusive scan by shuffle, then one warp scans the eight totals.
    #pragma unroll
    for (uint off = 1u; off < 32u; off <<= 1u) {
        const ushort src = ushort(lane >= off ? lane - off : 0u);
        const uint pe = simd_shuffle(e, src);
        const uint pw = simd_shuffle(w, src);
        const uint pt = simd_shuffle(tp, src);
        if (lane >= off) {
            e += pe;
            w += pw;
            tp += pt;
        }
    }
    if (lane == 31u) {
        warp_exact[warp] = e;
        warp_wide[warp] = w;
        warp_tile[warp] = tp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        uint we = lane < 8u ? warp_exact[lane] : 0u;
        uint ww = lane < 8u ? warp_wide[lane] : 0u;
        uint wt = lane < 8u ? warp_tile[lane] : 0u;
        #pragma unroll
        for (uint off = 1u; off < 8u; off <<= 1u) {
            const ushort src = ushort(lane >= off ? lane - off : 0u);
            const uint pe = simd_shuffle(we, src);
            const uint pw = simd_shuffle(ww, src);
            const uint pt = simd_shuffle(wt, src);
            if (lane >= off) {
                we += pe;
                ww += pw;
                wt += pt;
            }
        }
        if (lane < 8u) {
            warp_exact[lane] = we;
            warp_wide[lane] = ww;
            warp_tile[lane] = wt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp > 0u) {
        e += warp_exact[warp - 1u];
        w += warp_wide[warp - 1u];
        tp += warp_tile[warp - 1u];
    }
    threadgroup uint total_tiles;
    if (tid == experts - 1u) {
        total_tiles = tp;
    }
    if (tid < experts) {
        offsets[tid + 1] = e;
        padded[tid + 1] = w;
    }
    if (tid == 0u) {
        offsets[0] = 0u;
        padded[0] = 0u;
        cursor[experts] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < experts) {
        const uint own = ((count + pad - 1u) / pad) * pad;
        cursor[tid] = w - own;
        const uint mine = (count + pad - 1u) / pad;
        const uint start = tp - mine;
        for (uint k = 0u; k < mine; ++k) {
            tiles[start + k] = tid | (k * pad << 8u);
        }
    }
    if (tid == 0u) {
        const uint total = total_tiles;
        const uint extra = p[5];
        args[0] = (total + extra) * xtiles_gate;
        args[1] = 1u;
        args[2] = 1u;
        args[4] = (total + extra) * xtiles_down;
        args[5] = 1u;
        args[6] = 1u;
        args[8] = total * (xtiles_gate + xtiles_down);
        args[9] = 1u;
        args[10] = 1u;
        args[11] = total;
    }
    if (p[4] != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint words = total_tiles * (1u + xtiles_down);
        for (uint i = tid; i < words; i += 256u) {
            chain[i] = 0u;
        }
    }
}

// Prefix plus route scatter in one threadgroup, for short tree blocks.
// p = [experts, pad, xtiles_gate, xtiles_down, chain_zero, rows, top_k]
kernel void moe_prefix_scatter(device const uint *counts [[buffer(0)]],
                               device uint *offsets [[buffer(1)]],
                               device uint *padded [[buffer(2)]],
                               device uint *cursor [[buffer(3)]],
                               constant uint *p [[buffer(4)]],
                               device uint *tiles [[buffer(5)]],
                               device uint *args [[buffer(6)]],
                               device uint *chain [[buffer(7)]],
                               device const uint *chosen [[buffer(8)]],
                               device const float *wts [[buffer(9)]],
                               device uint *slot [[buffer(10)]],
                               device uint *token [[buffer(11)]],
                               device float *pw [[buffer(12)]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[0];
    const uint pad = p[1];
    const uint xtiles_gate = p[2];
    const uint xtiles_down = p[3];
    threadgroup uint warp_exact[8];
    threadgroup uint warp_wide[8];
    threadgroup uint warp_tile[8];
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    uint count = 0u;
    uint e = 0u;
    uint w = 0u;
    uint tp = 0u;
    if (tid < experts) {
        count = counts[tid];
        e = count;
        w = ((count + pad - 1u) / pad) * pad;
        tp = (count + pad - 1u) / pad;
    }
    const uint own_w = w;
    const uint mine = tp;
    #pragma unroll
    for (uint off = 1u; off < 32u; off <<= 1u) {
        const ushort src = ushort(lane >= off ? lane - off : 0u);
        const uint pe = simd_shuffle(e, src);
        const uint pw = simd_shuffle(w, src);
        const uint pt = simd_shuffle(tp, src);
        if (lane >= off) {
            e += pe;
            w += pw;
            tp += pt;
        }
    }
    if (lane == 31u) {
        warp_exact[warp] = e;
        warp_wide[warp] = w;
        warp_tile[warp] = tp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        uint we = lane < 8u ? warp_exact[lane] : 0u;
        uint ww = lane < 8u ? warp_wide[lane] : 0u;
        uint wt = lane < 8u ? warp_tile[lane] : 0u;
        #pragma unroll
        for (uint off = 1u; off < 8u; off <<= 1u) {
            const ushort src = ushort(lane >= off ? lane - off : 0u);
            const uint pe = simd_shuffle(we, src);
            const uint pw = simd_shuffle(ww, src);
            const uint pt = simd_shuffle(wt, src);
            if (lane >= off) {
                we += pe;
                ww += pw;
                wt += pt;
            }
        }
        if (lane < 8u) {
            warp_exact[lane] = we;
            warp_wide[lane] = ww;
            warp_tile[lane] = wt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp > 0u) {
        e += warp_exact[warp - 1u];
        w += warp_wide[warp - 1u];
        tp += warp_tile[warp - 1u];
    }
    const uint total = warp_tile[7];
    if (tid < experts) {
        offsets[tid + 1] = e;
        padded[tid + 1] = w;
        cursor[tid] = w - own_w;
        const uint start = tp - mine;
        for (uint k = 0u; k < mine; ++k) {
            tiles[start + k] = tid | (k * pad << 8u);
        }
    }
    if (tid == 0u) {
        offsets[0] = 0u;
        padded[0] = 0u;
        cursor[experts] = 0u;
        const uint extra = p[7];
        args[0] = (total + extra) * xtiles_gate;
        args[1] = 1u;
        args[2] = 1u;
        args[4] = (total + extra) * xtiles_down;
        args[5] = 1u;
        args[6] = 1u;
        args[8] = total * (xtiles_gate + xtiles_down);
        args[9] = 1u;
        args[10] = 1u;
        args[11] = total;
    }
    if (p[4] != 0u) {
        const uint words = total * (1u + xtiles_down);
        for (uint i = tid; i < words; i += 256u) {
            chain[i] = 0u;
        }
    }
    const uint rows = p[5];
    const uint top_k = p[6];
    const uint routes = rows * top_k;
    threadgroup uint choice[256];
    if (tid < routes) {
        choice[tid] = chosen[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= routes) {
        return;
    }
    const uint row = tid / top_k;
    const uint j = tid - row * top_k;
    const uint expert = chosen[tid];
    uint rank = 0u;
    for (uint i = 0u; i < routes; ++i) {
        if (i < tid && choice[i] == expert) {
            rank += 1u;
        }
    }
    const uint wide = padded[expert] + rank;
    slot[row * top_k + j] = wide;
    token[wide] = row;
    pw[wide] = wts[tid];
}

// Fused router top-k, shared gate, expert prefix/scatter and tile build for short tree blocks.
// p = [experts, top_k, rows, hidden, group, pad, xtiles_gate, xtiles_down, chain_zero, extra]
kernel void router_tree_fused(device const float *logits [[buffer(0)]],
                              device uint *chosen [[buffer(1)]],
                              device float *wts [[buffer(2)]],
                              device uint *counts [[buffer(3)]],
                              device const ushort *spacked [[buffer(4)]],
                              device const ushort *sscales [[buffer(5)]],
                              device const ushort *sbiases [[buffer(6)]],
                              device const float *mixed [[buffer(7)]],
                              device float *shared_scale [[buffer(8)]],
                              device uint *offsets [[buffer(9)]],
                              device uint *padded [[buffer(10)]],
                              device uint *cursor [[buffer(11)]],
                              device uint *tiles [[buffer(12)]],
                              device uint *args [[buffer(13)]],
                              device uint *chain [[buffer(14)]],
                              device uint *slot [[buffer(15)]],
                              device uint *token [[buffer(16)]],
                              device float *pw [[buffer(17)]],
                              constant uint *p [[buffer(18)]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[0];
    const uint top_k = p[1];
    const uint rows = p[2];
    const uint hidden = p[3];
    const uint group = p[4];
    const uint pad = p[5];
    const uint xtiles_gate = p[6];
    const uint xtiles_down = p[7];
    const uint extra = p[9];
    const uint routes = rows * top_k;
    threadgroup uint counts_sh[256];
    threadgroup uint choice_sh[256];
    threadgroup float wts_sh[256];
    threadgroup uint warp_exact[8];
    threadgroup uint warp_wide[8];
    threadgroup uint warp_tile[8];
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    counts_sh[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp < rows) {
        const uint row = warp;
        device const float *src = logits + row * experts;
        float mine[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint at = lane + i * 32u;
            mine[i] = at < experts ? src[at] : -1e30f;
        }
        uint picked[8];
        for (uint k = 0u; k < top_k; ++k) {
            float best = -1e30f;
            uint best_at = 0xFFFFFFFFu;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint at = lane + i * 32u;
                if (at >= experts) break;
                const float value = mine[i];
                if (value > best || (value == best && at < best_at)) {
                    best = value;
                    best_at = at;
                }
            }
            for (uint step = 16u; step >= 1u; step >>= 1u) {
                const float other = simd_shuffle_xor(best, step);
                const uint other_at = simd_shuffle_xor(best_at, step);
                if (other > best || (other == best && other_at < best_at)) {
                    best = other;
                    best_at = other_at;
                }
                if (step == 1u) break;
            }
            const uint winner = simd_shuffle(best_at, 0u);
            if ((winner & 31u) == lane) {
                mine[winner >> 5] = -1e30f;
            }
            picked[k] = winner;
        }
        float picked_value = lane < top_k ? src[picked[lane]] : -1e30f;
        float maximum = picked_value;
        #pragma unroll
        for (uint off = 4u; off >= 1u; off >>= 1u) {
            maximum = max(maximum, simd_shuffle_xor(maximum, off));
            if (off == 1u) break;
        }
        const float picked_exp = lane < top_k ? exp(picked_value - maximum) : 0.0f;
        float total = 0.0f;
        for (uint k = 0u; k < top_k; ++k) {
            total += simd_shuffle(picked_exp, ushort(k));
        }
        if (lane < top_k) {
            const uint id = picked[lane];
            const float value = picked_exp / total;
            chosen[row * top_k + lane] = id;
            choice_sh[row * top_k + lane] = id;
            wts[row * top_k + lane] = value;
            wts_sh[row * top_k + lane] = value;
            atomic_fetch_add_explicit(reinterpret_cast<threadgroup atomic_uint *>(&counts_sh[id]), 1u,
                                      memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = tid < experts ? counts_sh[tid] : 0u;
    if (tid < experts) {
        counts[tid] = count;
    }
    const uint own_w = ((count + pad - 1u) / pad) * pad;
    const uint mine_tiles = (count + pad - 1u) / pad;
    uint e = tid < experts ? count : 0u;
    uint w = tid < experts ? own_w : 0u;
    uint tp = tid < experts ? mine_tiles : 0u;
    #pragma unroll
    for (uint off = 1u; off < 32u; off <<= 1u) {
        const ushort src = ushort(lane >= off ? lane - off : 0u);
        const uint pe = simd_shuffle(e, src);
        const uint pwv = simd_shuffle(w, src);
        const uint pt = simd_shuffle(tp, src);
        if (lane >= off) {
            e += pe;
            w += pwv;
            tp += pt;
        }
    }
    if (lane == 31u) {
        warp_exact[warp] = e;
        warp_wide[warp] = w;
        warp_tile[warp] = tp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        uint we = lane < 8u ? warp_exact[lane] : 0u;
        uint ww = lane < 8u ? warp_wide[lane] : 0u;
        uint wt = lane < 8u ? warp_tile[lane] : 0u;
        #pragma unroll
        for (uint off = 1u; off < 8u; off <<= 1u) {
            const ushort src = ushort(lane >= off ? lane - off : 0u);
            const uint pe = simd_shuffle(we, src);
            const uint pww = simd_shuffle(ww, src);
            const uint pt = simd_shuffle(wt, src);
            if (lane >= off) {
                we += pe;
                ww += pww;
                wt += pt;
            }
        }
        if (lane < 8u) {
            warp_exact[lane] = we;
            warp_wide[lane] = ww;
            warp_tile[lane] = wt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp > 0u) {
        e += warp_exact[warp - 1u];
        w += warp_wide[warp - 1u];
        tp += warp_tile[warp - 1u];
    }
    const uint total = warp_tile[7];
    if (tid < experts) {
        offsets[tid + 1u] = e;
        padded[tid + 1u] = w;
        cursor[tid] = w - own_w;
        const uint start = tp - mine_tiles;
        for (uint k = 0u; k < mine_tiles; ++k) {
            tiles[start + k] = tid | (k * pad << 8u);
        }
    }
    if (tid == 0u) {
        offsets[0] = 0u;
        padded[0] = 0u;
        cursor[experts] = 0u;
        args[0] = (total + extra) * xtiles_gate;
        args[1] = 1u;
        args[2] = 1u;
        args[4] = (total + extra) * xtiles_down;
        args[5] = 1u;
        args[6] = 1u;
        args[8] = total * (xtiles_gate + xtiles_down);
        args[9] = 1u;
        args[10] = 1u;
        args[11] = total;
    }
    if (tid >= routes) {
        return;
    }
    const uint row = tid / top_k;
    const uint j = tid - row * top_k;
    const uint expert = choice_sh[tid];
    uint rank = 0u;
    for (uint i = 0u; i < routes; ++i) {
        if (i < tid && choice_sh[i] == expert) {
            rank += 1u;
        }
    }
    const uint wide = padded[expert] + rank;
    slot[row * top_k + j] = wide;
    token[wide] = row;
    pw[wide] = wts_sh[tid];
}

// Scatters each pair to its exact and padded row, and remembers both per slot.
// p = [rows, top_k, experts]
kernel void moe_scatter(device const uint *chosen [[buffer(0)]],
                        device const float *wts [[buffer(1)]],
                        device const uint *offsets [[buffer(2)]],
                        device const uint *padded [[buffer(3)]],
                        device uint *cursor [[buffer(4)]],
                        device uint *assign [[buffer(5)]],
                        device uint *slot [[buffer(6)]],
                        device uint *token [[buffer(7)]],
                        device const uint *p [[buffer(8)]],
                        device float *pw [[buffer(9)]],
                        uint tid [[thread_position_in_grid]]) {
    const uint rows = p[0];
    const uint top_k = p[1];
    const uint total = rows * top_k;
    threadgroup uint choice[256];
    const bool staged = total <= 256u;
    if (staged && tid < total) {
        choice[tid] = chosen[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= total) {
        return;
    }
    const uint row = tid / top_k;
    const uint j = tid - row * top_k;
    const uint expert = chosen[tid];
    // Wide chunks assign padded rows with atomics; per-row math is order independent.
    uint wide;
    if (staged) {
        uint rank = 0u;
        for (uint i = 0u; i < total; ++i) {
            if (i < tid && choice[i] == expert) {
                rank += 1u;
            }
        }
        wide = padded[expert] + rank;
    } else {
        wide = atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_uint *>(&cursor[expert]), 1u, memory_order_relaxed);
    }
    slot[row * top_k + j] = wide;
    token[wide] = row;
    // The router weight rides with the padded row, so the act pass needs no slots.
    pw[wide] = wts[tid];
}

// Silu gate times up, scaled by the pair's router weight.
// p = [padded, inter]
kernel void moe_act(device const float *gate [[buffer(0)]],
                    device const float *up [[buffer(1)]],
                    device const float *w [[buffer(2)]],
                    device float *out [[buffer(3)]],
                    device const uint *p [[buffer(4)]],
                    uint tgid [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    const uint padded = p[0];
    const uint inter = p[1];
    const uint at = tgid * 256u + tid;
    const uint row = at / inter;
    const uint index = at - row * inter;
    if (row >= padded) {
        return;
    }
    const float g = gate[row * inter + index];
    out[row * inter + index] = (g / (1.0f + exp(-g))) * up[row * inter + index] * w[row];
}

// Silu gate times up for one (token, slot) pair, scaled by its router weight.
// p = [rows, top_k, inter]; grid is [rows, top_k, inter/256], so nothing is padded.
kernel void moe_act_slots(device const float *gate [[buffer(0)]],
                          device const float *up [[buffer(1)]],
                          device const float *pw [[buffer(2)]],
                          device float *out [[buffer(3)]],
                          device half *out_half [[buffer(6)]],
                          device const uint *slot [[buffer(4)]],
                          device const uint *p [[buffer(5)]],
                          uint3 tgid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint top_k = p[1];
    const uint row = tgid.x;
    const uint j = tgid.y;
    if (row >= rows || j >= top_k) {
        return;
    }
    const uint pad = slot[row * top_k + j];
    const uint index = tgid.z * 256u + tid;
    const uint inter = p[2];
    if (index >= inter) {
        return;
    }
    const uint at = pad * inter + index;
    const float g = gate[at];
    const float value = (g / (1.0f + exp(-g))) * up[at] * pw[pad];
    out[at] = value;
    out_half[at] = half(value);
}

// Sums each token's eight expert rows and adds the shared expert residual.
// p = [rows, hidden, hc, top_k]
kernel void moe_reduce(device const float *partial [[buffer(0)]],
                       device const uint *slot [[buffer(1)]],
                       device const float *shared [[buffer(2)]],
                       device const float *shared_scale [[buffer(3)]],
                       device const float *inject [[buffer(4)]],
                       device float *routed [[buffer(5)]],
                       device float *hidden [[buffer(6)]],
                       device const uint *p [[buffer(7)]],
                       uint tgid [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lsize [[threads_per_threadgroup]]) {
    const uint rows = p[0];
    const uint hidden_width = p[1];
    const uint hc = p[2];
    const uint top_k = p[3];
    const uint splits = p[4];
    const uint row = tgid / splits;
    const uint split = tgid - row * splits;
    if (row >= rows) {
        return;
    }
    const uint quads = hidden_width >> 2;
    const uint per = (quads + splits - 1u) / splits;
    const uint q0 = split * per;
    const uint q1 = min(q0 + per, quads);
    // The residual is already folded into the hc copies below, so nothing else reads it.
    for (uint quad = q0 + tid; quad < q1; quad += lsize) {
        const uint index = quad * 4u;
        float4 acc = float4(0.0f);
        // Fixed slot order keeps the sum deterministic regardless of the sort.
        for (uint j = 0u; j < top_k; ++j) {
            const uint base = slot[row * top_k + j] * hidden_width + index;
            acc.x += partial[base];
            acc.y += partial[base + 1u];
            acc.z += partial[base + 2u];
            acc.w += partial[base + 3u];
        }
        const float scale = shared_scale[row];
        const uint local = row * hidden_width + index;
        float4 value = float4(
            acc.x + shared[local] * scale,
            acc.y + shared[local + 1u] * scale,
            acc.z + shared[local + 2u] * scale,
            acc.w + shared[local + 3u] * scale);
        for (uint copy = 0u; copy < hc; ++copy) {
            const uint at = (row * hc + copy) * hidden_width + index;
            const float coef = inject[row * hc + copy];
            hidden[at] += value.x * coef;
            hidden[at + 1u] += value.y * coef;
            hidden[at + 2u] += value.z * coef;
            hidden[at + 3u] += value.w * coef;
        }
    }
}

// Half-partial variant of moe_reduce for wide prefill chunks.
kernel void moe_reduce_half(device const half *partial [[buffer(0)]],
                            device const uint *slot [[buffer(1)]],
                            device const float *shared [[buffer(2)]],
                            device const float *shared_scale [[buffer(3)]],
                            device const float *inject [[buffer(4)]],
                            device float *routed [[buffer(5)]],
                            device float *hidden [[buffer(6)]],
                            device const uint *p [[buffer(7)]],
                            uint tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lsize [[threads_per_threadgroup]]) {
    const uint rows = p[0];
    const uint hidden_width = p[1];
    const uint hc = p[2];
    const uint top_k = p[3];
    const uint splits = p[4];
    const uint row = tgid / splits;
    const uint split = tgid - row * splits;
    if (row >= rows) {
        return;
    }
    const uint quads = hidden_width >> 2;
    const uint per = (quads + splits - 1u) / splits;
    const uint q0 = split * per;
    const uint q1 = min(q0 + per, quads);
    for (uint quad = q0 + tid; quad < q1; quad += lsize) {
        const uint index = quad * 4u;
        float4 acc = float4(0.0f);
        for (uint j = 0u; j < top_k; ++j) {
            const uint base = slot[row * top_k + j] * hidden_width + index;
            const half4 part = *reinterpret_cast<device const half4 *>(partial + base);
            acc += float4(part);
        }
        const float scale = shared_scale[row];
        const uint local = row * hidden_width + index;
        const float4 shared_row = *reinterpret_cast<device const float4 *>(shared + local);
        const float4 value = acc + shared_row * scale;
        for (uint copy = 0u; copy < hc; ++copy) {
            const uint at = (row * hc + copy) * hidden_width + index;
            const float coef = inject[row * hc + copy];
            device float4 *cell = reinterpret_cast<device float4 *>(hidden + at);
            *cell = *cell + value * coef;
        }
    }
}

// Per-row q/k norm and rope over a whole chunk, one threadgroup per head.
// p = [head_dim, rotary, theta, kv_dim, heads, q_stride]
kernel void q4_attn_qkv_rows(device const float *q [[buffer(0)]],
                             device const float *qw [[buffer(1)]],
                             device float *qn [[buffer(2)]],
                             device const float *k [[buffer(3)]],
                             device const float *v [[buffer(4)]],
                             device const float *kw [[buffer(5)]],
                             device half *keys [[buffer(6)]],
                             device half *values [[buffer(7)]],
                             device const uint *p [[buffer(8)]],
                             device const uint *positions [[buffer(9)]],
                             device const uint *count [[buffer(10)]],
                             uint3 tgid [[threadgroup_position_in_grid]],
                             uint3 local [[thread_position_in_threadgroup]]) {
    const uint tid = local.x;
    threadgroup float shared[8];
    const uint head_dim = p[0];
    const uint rotary = p[1];
    const float theta = as_type<float>(p[2]);
    const uint kv_dim = p[3];
    const uint heads = p[4];
    const uint q_stride = p[5];
    const uint row = tgid.x;
    const uint live_rows = count[0];
    const uint slot = tgid.y;
    const uint position = positions[row];
    const uint half_dim = rotary / 2;
    const uint q_width = heads * head_dim;
    const uint tail_q = p[6];
    if (tail_q != 0u) {
        if (row >= live_rows) {
            return;
        }
        const uint kv_heads_n = kv_dim / head_dim;
        if (slot < kv_heads_n) {
            const uint head = slot;
            device const float *ksrc = k + row * kv_dim + head * head_dim;
            device half *kdst = keys + position * kv_dim + head * head_dim;
            float ksum = 0.0f;
            for (uint index = tid; index < head_dim; index += 256u) {
                ksum += ksrc[index] * ksrc[index];
            }
            const float kscale = rsqrt(group_sum(ksum, shared, tid, 256u) / float(head_dim) + 1e-6f);
            for (uint index = tid; index < head_dim; index += 256u) {
                kdst[index] = half(ksrc[index] * kscale * kw[index]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < half_dim) {
                const float inv = powr(theta, float(2 * tid) / float(rotary));
                const float angle = float(position) / inv;
                const float sine = sin(angle);
                const float cosine = cos(angle);
                const float first = float(kdst[tid]);
                const float second = float(kdst[tid + half_dim]);
                kdst[tid] = half(first * cosine - second * sine);
                kdst[tid + half_dim] = half(second * cosine + first * sine);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device const float *vsrc = v + row * kv_dim + head * head_dim;
            device half *vdst = values + position * kv_dim + head * head_dim;
            for (uint index = tid; index < head_dim; index += 256u) {
                vdst[index] = half(vsrc[index]);
            }
        } else if (row + 1u == live_rows) {
            for (uint head = 0u; head < heads; ++head) {
                device const float *src = q + head * head_dim * 2u;
                device float *dst = qn + head * head_dim;
                float qsum = 0.0f;
                for (uint index = tid; index < head_dim; index += 256u) {
                    qsum += src[index] * src[index];
                }
                const float qscale = rsqrt(group_sum(qsum, shared, tid, 256u) / float(head_dim) + 1e-6f);
                for (uint index = tid; index < head_dim; index += 256u) {
                    dst[index] = src[index] * qscale * qw[index];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < half_dim) {
                    const float inv = powr(theta, float(2 * tid) / float(rotary));
                    const float angle = float(position) / inv;
                    const float sine = sin(angle);
                    const float cosine = cos(angle);
                    const float first = dst[tid];
                    const float second = dst[tid + half_dim];
                    dst[tid] = first * cosine - second * sine;
                    dst[tid + half_dim] = second * cosine + first * sine;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }
    // Query heads first, then the two KV heads share the same rotation.
    if (slot < heads) {
        device float *dst = qn + row * q_width + slot * head_dim;
        if (row >= live_rows) {
            for (uint index = tid; index < head_dim; index += 256u) {
                dst[index] = 0.0f;
            }
            return;
        }
        device const float *src = q + row * q_stride + slot * head_dim * 2;
        float sum = 0.0f;
        for (uint index = tid; index < head_dim; index += 256u) {
            sum += src[index] * src[index];
        }
        const float scale = rsqrt(group_sum(sum, shared, tid, 256u) / float(head_dim) + 1e-6f);
        for (uint index = tid; index < head_dim; index += 256u) {
            dst[index] = src[index] * scale * qw[index];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < half_dim) {
            const float inv = powr(theta, float(2 * tid) / float(rotary));
            const float angle = float(position) / inv;
            const float sine = sin(angle);
            const float cosine = cos(angle);
            const float first = dst[tid];
            const float second = dst[tid + half_dim];
            dst[tid] = first * cosine - second * sine;
            dst[tid + half_dim] = second * cosine + first * sine;
        }
        return;
    }
    if (row >= live_rows) {
        return;
    }
    const uint head = slot - heads;
    device const float *ksrc = k + row * kv_dim + head * head_dim;
    device half *kdst = keys + position * kv_dim + head * head_dim;
    float sum = 0.0f;
    for (uint index = tid; index < head_dim; index += 256u) {
        sum += ksrc[index] * ksrc[index];
    }
    const float scale = rsqrt(group_sum(sum, shared, tid, 256u) / float(head_dim) + 1e-6f);
    for (uint index = tid; index < head_dim; index += 256u) {
        kdst[index] = half(ksrc[index] * scale * kw[index]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < half_dim) {
        const float inv = powr(theta, float(2 * tid) / float(rotary));
        const float angle = float(position) / inv;
        const float sine = sin(angle);
        const float cosine = cos(angle);
        const float first = float(kdst[tid]);
        const float second = float(kdst[tid + half_dim]);
        kdst[tid] = half(first * cosine - second * sine);
        kdst[tid + half_dim] = half(second * cosine + first * sine);
    }
    device const float *vsrc = v + row * kv_dim + head * head_dim;
    device half *vdst = values + position * kv_dim + head * head_dim;
    for (uint index = tid; index < head_dim; index += 256u) {
        vdst[index] = half(vsrc[index]);
    }
}

// Copies the live last row of a padded chunk plan into row zero.
kernel void q4_copy_last_row(device const float *src [[buffer(0)]],
                             device float *dst [[buffer(1)]],
                             device const uint *count [[buffer(2)]],
                             constant uint *p [[buffer(3)]],
                             uint tid [[thread_position_in_grid]]) {
    const uint width = p[0];
    const uint src_stride = p[1];
    if (tid >= width) {
        return;
    }
    const uint row = count[0] - 1u;
    dst[tid] = src[row * src_stride + tid];
}

// Tensor-pipe causal attention: 32 query rows over 128-key tiles, float operands.
// p = [head_dim, heads, kv_heads, kv_dim, qn_stride, q_width, gate_stride, rows]
kernel void q4_attn_flash_rows(device float *query_in [[buffer(0)]],
                               device float *gate_in [[buffer(1)]],
                               device half *keys [[buffer(2)]],
                               device half *values [[buffer(3)]],
                               device float *out [[buffer(4)]],
                               constant uint *p [[buffer(5)]],
                               device const uint *lengths [[buffer(6)]],
                               device float *partial_out [[buffer(7)]],
                               device float *partial_stats [[buffer(8)]],
                               threadgroup float *scratch [[threadgroup(0)]],
                               uint3 tgid [[threadgroup_position_in_grid]],
                               uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr uint M = 32u;
    constexpr uint N = 128u;
    constexpr uint D = 256u;
    const uint head = tgid.y;
    const uint row0 = tgid.x * M;
    const uint heads = p[1];
    const uint kv_heads = p[2];
    const uint kv_dim = p[3];
    const uint q_stride = p[4];
    const uint gate_stride = p[6];
    const uint total_rows = p[7];
    const uint splits = max(1u, p[8]);
    const uint split = splits > 1u ? tgid.z : 0u;
    const uint kv_head = head / (heads / kv_heads);
    const float scale = 1.0f / sqrt(float(D));

    threadgroup float *tile = scratch;
    threadgroup float *row_max = tile + M * N;
    threadgroup float *row_sum = row_max + M;
    threadgroup float *prev_scale = row_sum + M;
    threadgroup uint *row_len = reinterpret_cast<threadgroup uint *>(prev_scale + M);

    // Stage the per-row softmax state once for the whole group.
    if (tp < M) {
        const uint row = row0 + tp;
        row_len[tp] = row < total_rows ? lengths[row] : 0u;
        row_max[tp] = -INFINITY;
        row_sum[tp] = 0.0f;
        prev_scale[tp] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint vrows = min(M, total_rows - row0);
    const uint max_len = vrows == 0u ? 0u : row_len[vrows - 1u];
    if (max_len == 0u) {
        if (splits > 1u) {
            if (tp < M && row0 + tp < total_rows) {
                const uint at = ((split * total_rows + row0 + tp) * heads + head) * 2u;
                partial_stats[at] = -INFINITY;
                partial_stats[at + 1u] = 0.0f;
            }
        } else {
            for (uint i = tp; i < vrows * D; i += 128u) {
                const uint m = i / D;
                const uint d = i - m * D;
                out[(row0 + m) * q_stride + head * D + d] = 0.0f;
            }
        }
        return;
    }

    // Queries, keys and values read straight from the cache, no staging copy.
    auto qt = tensor(query_in + row0 * q_stride + head * D,
                     dextents<int, 2>{int(D), int(M)}, array<int, 2>{1, int(q_stride)});
    auto q0 = qt.slice<D, M>(0, 0);
    constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> qk;
    auto st = tensor(tile, dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    auto s0 = st.slice<N, M>(0, 0);

    // The output tile is the live accumulator for every key tile.
    constexpr auto pv_desc = matmul2d_descriptor(M, D, N, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> pv;
    auto pt = tensor(tile, dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    auto p0 = pt.slice<N, M>(0, 0);
    auto first_v = tensor(values, dextents<int, 2>{int(D), int(N)},
                          array<int, 2>{1, int(kv_dim)});
    auto first_v0 = first_v.slice<D, N>(0, 0);
    auto running = pv.get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), float>();
    for (uint16_t i = 0u; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i)) {
            running[i] = 0.0f;
        }
    }

    const uint row = tp >> 2u;
    const uint part = tp & 3u;
    threadgroup float4 *row_scores = reinterpret_cast<threadgroup float4 *>(tile + row * N);
    const uint end_tile = (max_len + N - 1u) / N;
    const uint t_begin = splits > 1u ? (end_tile * split) / splits : 0u;
    const uint t_end = splits > 1u ? (end_tile * (split + 1u)) / splits : end_tile;
    for (uint t = t_begin; t < t_end; ++t) {
        auto kt = tensor(keys + t * N * kv_dim + kv_head * D,
                         dextents<int, 2>{int(D), int(N)}, array<int, 2>{1, int(kv_dim)});
        auto k0 = kt.slice<D, N>(0, 0);
        auto scores = qk.get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        qk.run(q0, k0, scores);
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Keys past a row's position are masked, so each row sees its own prefix.
        const int limit = int(row_len[row]) - int(t * N);
        float logits[32];
        float tile_max = -INFINITY;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const uint run = r * 4u + part;
            float4 score = row_scores[run] * scale;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const int key = int(run * 4u + j);
                logits[r * 4u + j] = key < limit ? score[j] : -INFINITY;
                tile_max = max(tile_max, logits[r * 4u + j]);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        // A fully masked tile only needs zeros; the running state stays put.
        float correction = 1.0f;
        if (tile_max > -INFINITY) {
            const float next_max = max(row_max[row], tile_max);
            correction = exp(row_max[row] - next_max);
            float tile_sum = 0.0f;
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                float4 exponents;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    exponents[j] = exp(logits[r * 4u + j] - next_max);
                    tile_sum += exponents[j];
                }
                row_scores[r * 4u + part] = exponents;
            }
            tile_sum += simd_shuffle_xor(tile_sum, 1);
            tile_sum += simd_shuffle_xor(tile_sum, 2);
            if (part == 0u) {
                row_sum[row] = row_sum[row] * correction + tile_sum;
                row_max[row] = next_max;
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                row_scores[r * 4u + part] = float4(0.0f);
            }
        }
        if (part == 0u) {
            prev_scale[row] = correction;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale the running output for the row's new maximum, then add this tile.
        for (uint16_t i = 0u; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) {
                continue;
            }
            const auto ids = running.get_multidimensional_index(i);
            running[i] *= prev_scale[ids[1]];
        }
        auto vt = tensor(values + t * N * kv_dim + kv_head * D,
                         dextents<int, 2>{int(D), int(N)}, array<int, 2>{1, int(kv_dim)});
        auto v0 = vt.slice<D, N>(0, 0);
        pv.run(p0, v0, running);
        // The score tile is reused by the next QK store, so PV must finish first.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize and gate the output rows, skipping any past the chunk.
    for (uint16_t i = 0u; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) {
            continue;
        }
        const auto ids = running.get_multidimensional_index(i);
        const uint m = uint(ids[1]);
        const uint d = uint(ids[0]);
        const uint row_at = row0 + m;
        if (row_at >= total_rows) {
            continue;
        }
        if (splits > 1u) {
            partial_out[(split * total_rows + row_at) * q_stride + head * D + d] = running[i];
        } else {
            const float gate = gate_in[row_at * gate_stride + head * D * 2u + D + d];
            out[row_at * q_stride + head * D + d] =
                running[i] / row_sum[m] / (1.0f + exp(-gate));
        }
    }
    if (splits > 1u && tp < M && row0 + tp < total_rows) {
        const uint at = ((split * total_rows + row0 + tp) * heads + head) * 2u;
        partial_stats[at] = row_max[tp];
        partial_stats[at + 1u] = row_sum[tp];
    }
}

// Merges split-history flash attention partials and applies the output gate.
// p = [head_dim, heads, kv_heads, kv_dim, q_stride, q_width, gate_stride, rows, splits]
kernel void q4_attn_flash_merge_rows(device const float *partial_out [[buffer(0)]],
                                     device const float *partial_stats [[buffer(1)]],
                                     device const float *gate_in [[buffer(2)]],
                                     device float *out [[buffer(3)]],
                                     constant uint *p [[buffer(4)]],
                                     uint3 tgid [[threadgroup_position_in_grid]],
                                     uint d [[thread_index_in_threadgroup]]) {
    constexpr uint D = 256u;
    const uint heads = p[1];
    const uint q_stride = p[4];
    const uint gate_stride = p[6];
    const uint total_rows = p[7];
    const uint splits = max(1u, p[8]);
    const uint row = tgid.x;
    const uint head = tgid.y;
    if (row >= total_rows || head >= heads || d >= D) {
        return;
    }
    float top = -INFINITY;
    for (uint s = 0u; s < splits; ++s) {
        const uint at = ((s * total_rows + row) * heads + head) * 2u;
        const float sum = partial_stats[at + 1u];
        if (sum > 0.0f) {
            top = max(top, partial_stats[at]);
        }
    }
    if (!isfinite(top)) {
        out[row * q_stride + head * D + d] = 0.0f;
        return;
    }
    float total = 0.0f;
    float acc = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        const uint at = ((s * total_rows + row) * heads + head) * 2u;
        const float sum = partial_stats[at + 1u];
        if (sum <= 0.0f) {
            continue;
        }
        const float weight = exp(partial_stats[at] - top);
        total += sum * weight;
        acc += partial_out[(s * total_rows + row) * q_stride + head * D + d] * weight;
    }
    const float gate = gate_in[row * gate_stride + head * D * 2u + D + d];
    out[row * q_stride + head * D + d] =
        total > 0.0f ? acc / total / (1.0f + exp(-gate)) : 0.0f;
}

// Causal softmax for every row at once, one threadgroup per row and head.
// p = [head_dim, heads, kv_heads, kv_dim, qn_stride, q_width, gate_stride]
// Eight warps split positions, and eight rows share one key and value read.
kernel void q4_attn_decode_rows(device const float *query_in [[buffer(0)]],
                                device const float *gate_in [[buffer(1)]],
                                device const half *keys [[buffer(2)]],
                                device const half *values [[buffer(3)]],
                                device float *out [[buffer(4)]],
                                device const uint *p [[buffer(5)]],
                                device const uint *lengths [[buffer(6)]],
                                uint3 tgid [[threadgroup_position_in_grid]],
                                uint3 local [[thread_position_in_threadgroup]]) {
    const uint tid = local.x;
    const uint head_dim = p[0];
    const uint heads = p[1];
    const uint kv_heads = p[2];
    const uint kv_dim = p[3];
    const uint qn_stride = p[4];
    const uint q_width = p[5];
    const uint gate_stride = p[6];
    const uint total_rows = p[7];
    const uint head = tgid.y;
    const uint kv_head = head / (heads / kv_heads);
    const uint lane = tid & 31u;
    const uint part = tid >> 5u;
    const uint wide = head_dim >> 5;
    const float scale = 1.0f / sqrt(float(head_dim));
    const uint row0 = tgid.x * 8u;
    uint row_len[8];
    float acc[8][8];
    float rmax[8];
    float rsum[8];
    uint max_len = 0u;
    // Every row keeps its own softmax state, and the longest row drives the scan.
    #pragma unroll
    for (uint r = 0; r < 8; ++r) {
        const uint row = row0 + r;
        row_len[r] = row < total_rows ? lengths[row] : 0u;
        max_len = max(max_len, row_len[r]);
        rmax[r] = -1e30f;
        rsum[r] = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            acc[r][i] = 0.0f;
        }
    }
    if (max_len == 0u) {
        return;
    }
    for (uint position = part; position < max_len; position += 8u) {
        device const half *krow = keys + position * kv_dim + kv_head * head_dim + lane * wide;
        device const half *vrow = values + position * kv_dim + kv_head * head_dim + lane * wide;
        const float4 k0 = float4(float(krow[0]), float(krow[1]), float(krow[2]), float(krow[3]));
        const float4 k1 = float4(float(krow[4]), float(krow[5]), float(krow[6]), float(krow[7]));
        const float4 v0 = float4(float(vrow[0]), float(vrow[1]), float(vrow[2]), float(vrow[3]));
        const float4 v1 = float4(float(vrow[4]), float(vrow[5]), float(vrow[6]), float(vrow[7]));
        // The key and value rows are already in registers, so a row only adds its dot.
        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
            if (position < row_len[r]) {
                device const float *qrow = query_in + (row0 + r) * qn_stride
                                         + head * head_dim + lane * wide;
                float dot = 0.0f;
                dot += qrow[0] * k0.x;
                dot += qrow[1] * k0.y;
                dot += qrow[2] * k0.z;
                dot += qrow[3] * k0.w;
                dot += qrow[4] * k1.x;
                dot += qrow[5] * k1.y;
                dot += qrow[6] * k1.z;
                dot += qrow[7] * k1.w;
                const float score = simd_sum(dot) * scale;
                const float next_max = max(rmax[r], score);
                const float correction = exp(rmax[r] - next_max);
                const float weight = exp(score - next_max);
                rsum[r] = rsum[r] * correction + weight;
                rmax[r] = next_max;
                acc[r][0] = acc[r][0] * correction + weight * v0.x;
                acc[r][1] = acc[r][1] * correction + weight * v0.y;
                acc[r][2] = acc[r][2] * correction + weight * v0.z;
                acc[r][3] = acc[r][3] * correction + weight * v0.w;
                acc[r][4] = acc[r][4] * correction + weight * v1.x;
                acc[r][5] = acc[r][5] * correction + weight * v1.y;
                acc[r][6] = acc[r][6] * correction + weight * v1.z;
                acc[r][7] = acc[r][7] * correction + weight * v1.w;
            }
        }
    }
    // The warp merge runs one row at a time so the scratch stays small.
    threadgroup float partial[2048];
    threadgroup float rows_max[256];
    threadgroup float rows_sum[256];
    const uint slot = part * 32u + lane;
    #pragma unroll
    for (uint r = 0; r < 8; ++r) {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            partial[slot * 8u + i] = acc[r][i];
        }
        rows_max[slot] = rmax[r];
        rows_sum[slot] = rsum[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0u) {
            float top = rows_max[lane];
            #pragma unroll
            for (uint other = 1; other < 8u; ++other) {
                top = max(top, rows_max[other * 32u + lane]);
            }
            float total = 0.0f;
            float merged[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                merged[i] = 0.0f;
            }
            #pragma unroll
            for (uint other = 0; other < 8u; ++other) {
                const uint at = other * 32u + lane;
                const float weight = exp(rows_max[at] - top);
                total += rows_sum[at] * weight;
                #pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    merged[i] += partial[at * 8u + i] * weight;
                }
            }
            const uint row = row0 + r;
            if (row < total_rows) {
                device const float *gate = gate_in + row * gate_stride
                                        + head * head_dim * 2 + head_dim + lane * wide;
                device float *dst = out + row * q_width + head * head_dim + lane * wide;
                #pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    const float value = merged[i] / total;
                    dst[i] = value * (1.0f / (1.0f + exp(-gate[i])));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// One word marks that a plan executed, so a probe can distrust stale buffers.
kernel void mark_u32(device uint *dst [[buffer(0)]],
                     constant uint &value [[buffer(1)]],
                     uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        dst[0] = value;
    }
}

// The draft's tap: mean over the hyper streams of the normalized layer output.
// p = [hidden, copies, rows]
kernel void hyper_stream_mean(device const float *normed [[buffer(0)]],
                              device float *out [[buffer(1)]],
                              constant uint *p [[buffer(2)]],
                              uint at [[thread_position_in_grid]]) {
    const uint hidden = p[0];
    const uint copies = p[1];
    const uint rows = p[2];
    const uint row = at / hidden;
    const uint index = at - row * hidden;
    if (row >= rows) {
        return;
    }
    const uint base = row * copies * hidden + index;
    float sum = 0.0f;
    for (uint copy = 0u; copy < copies; ++copy) {
        sum += normed[base + copy * hidden];
    }
    out[at] = sum / float(copies);
}

// PLE gate over every (row, hyper copy) pair in one dispatch.
// p = [hidden, eps bits, hc, embed_stride]
kernel void q4_ple_gate_rows(device const float *key [[buffer(0)]],
                             device const float *hidden [[buffer(1)]],
                             device const float *norm_key [[buffer(2)]],
                             device const float *norm_query [[buffer(3)]],
                             device const float *value [[buffer(4)]],
                             device float *gated [[buffer(5)]],
                             device float *rms [[buffer(6)]],
                             device const uint *p [[buffer(7)]],
                             uint3 tgid [[threadgroup_position_in_grid]],
                             uint3 local [[thread_position_in_threadgroup]],
                             uint3 tsize [[threads_per_threadgroup]]) {
    const uint tid = local.x;
    const uint lsize = tsize.x;
    threadgroup float shared[8];
    const uint width = p[0];
    const float eps = as_type<float>(p[1]);
    const uint hc = p[2];
    const uint embed = p[3];
    const uint row = tgid.x;
    const uint copy = tgid.y;
    const uint base = (row * hc + copy) * width;
    const uint nbase = copy * width;
    float key_sum = 0.0f;
    float hidden_sum = 0.0f;
    for (uint index = tid; index < width; index += lsize) {
        const float k = key[base + index];
        const float h = hidden[base + index];
        key_sum += k * k;
        hidden_sum += h * h;
    }
    key_sum = group_sum(key_sum, shared, tid, lsize);
    hidden_sum = group_sum(hidden_sum, shared, tid, lsize);
    const float key_scale = rsqrt(key_sum / float(width) + eps);
    const float hidden_scale = rsqrt(hidden_sum / float(width) + eps);
    float dot = 0.0f;
    for (uint index = tid; index < width; index += lsize) {
        dot += (key[base + index] * key_scale * norm_key[nbase + index])
             * (hidden[base + index] * hidden_scale * norm_query[nbase + index]);
    }
    dot = group_sum(dot, shared, tid, lsize);
    float gate = dot / sqrt(float(width));
    gate = copysign(sqrt(max(fabs(gate), 1e-6f)), gate);
    gate = 1.0f / (1.0f + exp(-gate));
    const uint vbase = row * embed;
    float gated_sum = 0.0f;
    for (uint index = tid; index < width; index += lsize) {
        const float gated_value = gate * value[vbase + index];
        gated[base + index] = gated_value;
        gated_sum += gated_value * gated_value;
    }
    gated_sum = group_sum(gated_sum, shared, tid, lsize);
    if (tid == 0u) {
        rms[row * hc + copy] = rsqrt(gated_sum / float(width) + eps);
    }
}

// PLE short convolution walking all chunk rows per channel.
// p = [wide, hidden, taps, dilation, history, rows]
kernel void q4_ple_conv_rows(device const float *gated [[buffer(0)]],
                             device const float *rms [[buffer(1)]],
                             device const float *norm_conv [[buffer(2)]],
                             device const float *weight [[buffer(3)]],
                             device float *state [[buffer(4)]],
                             device float *hidden [[buffer(5)]],
                             device const uint *p [[buffer(7)]],
                             uint tid [[thread_position_in_grid]]) {
    const uint width = p[0];
    const uint group = p[1];
    const uint taps = p[2];
    const uint dilation = p[3];
    const uint history = p[4];
    const uint rows = p[5];
    if (tid >= width) {
        return;
    }
    const uint copies = width / group;
    const uint copy = tid / group;
    for (uint row = 0u; row < rows; ++row) {
        const uint at = row * width + tid;
        const float normed = fma(fma(gated[at], rms[row * copies + copy], 0.0f), norm_conv[tid], 0.0f);
        float sum = weight[tid * taps + taps - 1] * normed;
        for (uint tap = 0u; tap < taps - 1u; ++tap) {
            sum += weight[tid * taps + tap] * state[tap * dilation * width + tid];
        }
        const float value = sum / (1.0f + exp(-sum));
        hidden[at] += gated[at] + value;
        for (uint slot = 0u; slot + 1u < history; ++slot) {
            state[slot * width + tid] = state[(slot + 1u) * width + tid];
        }
        state[(history - 1u) * width + tid] = normed;
    }
}

kernel void q4_ple_conv_rows_masked(device const float *gated [[buffer(0)]],
                             device const float *rms [[buffer(1)]],
                             device const float *norm_conv [[buffer(2)]],
                             device const float *weight [[buffer(3)]],
                             device float *state [[buffer(4)]],
                             device float *hidden [[buffer(5)]],
                             device const uint *p [[buffer(7)]],
                             device const uint *count [[buffer(6)]],
                             uint tid [[thread_position_in_grid]]) {
    const uint width = p[0];
    const uint group = p[1];
    const uint taps = p[2];
    const uint dilation = p[3];
    const uint history = p[4];
    const uint rows = count[0];
    if (tid >= width) {
        return;
    }
    const uint copies = width / group;
    const uint copy = tid / group;
    for (uint row = 0u; row < rows; ++row) {
        const uint at = row * width + tid;
        const float normed = fma(fma(gated[at], rms[row * copies + copy], 0.0f), norm_conv[tid], 0.0f);
        float sum = weight[tid * taps + taps - 1] * normed;
        for (uint tap = 0u; tap < taps - 1u; ++tap) {
            sum += weight[tid * taps + tap] * state[tap * dilation * width + tid];
        }
        const float value = sum / (1.0f + exp(-sum));
        hidden[at] += gated[at] + value;
        for (uint slot = 0u; slot + 1u < history; ++slot) {
            state[slot * width + tid] = state[(slot + 1u) * width + tid];
        }
        state[(history - 1u) * width + tid] = normed;
    }
}


// Fused hyper-connection mix-up: four copy tiles per hidden tile, accumulated
// in copy order exactly as hyper_mix, with no upmix buffer traffic.
// p = [cols, group, rows, batch, x_ld, hidden, wide, hc]
kernel void gemm_q4_hyper_up_mix(device const uint *packed [[buffer(0)]],
                                 device const ushort *scales [[buffer(1)]],
                                 device const ushort *biases [[buffer(2)]],
                                 device float *x [[buffer(3)]],
                                 device const float *normed [[buffer(4)]],
                                 device float *mixed [[buffer(5)]],
                                 device half *mixed_half [[buffer(6)]],
                                 device const uint *p [[buffer(7)]],
                                 threadgroup half *stage [[threadgroup(0)]],
                                 uint3 tgid [[threadgroup_position_in_grid]],
                                 uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint batch = p[3];
    const uint x_ld = p[4];
    const uint hidden = p[5];
    const uint wide = p[6];
    const uint hc = p[7];
    const uint nwidth = 64u;
    const uint mwidth = 64u;
    const uint kstep = 64u;
    const uint h0 = tgid.x * nwidth;
    const uint m0 = tgid.y * mwidth;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint steps = cols / kstep;
    const uint ncol = tp & 63u;
    const uint kq = (tp >> 6u) * 32u;
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), int(mwidth)},
                     array<int, 2>{1, int(x_ld)});
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_first = at.slice<64, 64>(0, 0);
    auto bt_zero = tensor(stage, dextents<int, 2>{int(kstep), int(nwidth)},
                          array<int, 2>{1, int(kstep)}).slice<64, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(bt_zero), float>();
    float sum[64];
    #pragma unroll
    for (uint i = 0u; i < 64u; ++i) sum[i] = 0.0f;
    auto load = [&](uint copy_n0, uint t, uint buf) {
        const uint k0 = t * kstep;
        const uint kk = k0 + kq;
        const uint row = copy_n0 + ncol;
        const bool live = row < rows && kk < cols;
        uint4 w4 = uint4(0u, 0u, 0u, 0u);
        float sc = 0.0f;
        float bi = 0.0f;
        if (live) {
            w4 = *reinterpret_cast<device const uint4 *>(packed + row * words + (kk >> 3u));
            sc = bf16_value(scales[row * groups + kk / group]);
            bi = bf16_value(biases[row * groups + kk / group]);
        }
        threadgroup half *dst = &stage[buf * nwidth * kstep + ncol * kstep + kq];
        const uint ws[4] = {w4.x, w4.y, w4.z, w4.w};
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint w = ws[wi];
            const uint p0 = (w & 0xFu) | ((w & 0xF0u) << 12u);
            const uint p1 = ((w >> 8u) & 0xFu) | (((w >> 8u) & 0xF0u) << 12u);
            const uint p2 = ((w >> 16u) & 0xFu) | (((w >> 16u) & 0xF0u) << 12u);
            const uint p3 = ((w >> 24u) & 0xFu) | (((w >> 24u) & 0xF0u) << 12u);
            const half sh = half(sc);
            const half bh = half(bi);
            const half2 sc2 = half2(sh, sh);
            const half2 bi2 = half2(bh, bh);
            const half2 o0 = fma(as_type<half2>(p0 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 o1 = fma(as_type<half2>(p1 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 o2 = fma(as_type<half2>(p2 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 o3 = fma(as_type<half2>(p3 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            *reinterpret_cast<threadgroup uint4 *>(dst + wi * 8u) =
                uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
        }
    };
    for (uint copy = 0u; copy < hc; ++copy) {
        const uint copy_n0 = copy * hidden + h0;
        load(copy_n0, 0u, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        for (uint t = 0u; t < steps; ++t) {
            const uint buf = t & 1u;
            if (t + 1u < steps) load(copy_n0, t + 1u, buf ^ 1u);
            auto a0 = at.slice<64, 64>(int(t * kstep), 0);
            auto bt_cur = tensor(stage + buf * nwidth * kstep, dextents<int, 2>{int(kstep), int(nwidth)},
                                 array<int, 2>{1, int(kstep)});
            auto b0 = bt_cur.slice<64, 64>(0, 0);
            op.run(a0, b0, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto ids = acc.get_multidimensional_index(i);
            const uint m = m0 + uint(ids[1]);
            if (m < batch) {
                const float up = acc[i];
                const float gate = 1.0f / (1.0f + exp(-up));
                sum[i] = fma(gate, normed[m * wide + copy_n0 + uint(ids[0])], sum[i]);
            }
        }
        #pragma unroll
        for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint h = h0 + uint(ids[0]);
        if (m < batch && h < hidden) {
            const float value = sum[i] * (1.0f / float(hc));
            mixed[m * hidden + h] = value;
            mixed_half[m * hidden + h] = half(value);
        }
    }
}

kernel void gemm_q4_hyper_up_mix_h(device const uint *packed [[buffer(0)]],
                                   device const ushort *scales [[buffer(1)]],
                                   device const ushort *biases [[buffer(2)]],
                                   device half *x [[buffer(3)]],
                                   device const half *normed [[buffer(4)]],
                                   device float *mixed [[buffer(5)]],
                                   device half *mixed_half [[buffer(6)]],
                                   device const uint *p [[buffer(7)]],
                                   threadgroup half *stage [[threadgroup(0)]],
                                   uint3 tgid [[threadgroup_position_in_grid]],
                                   uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint batch = p[3];
    const uint x_ld = p[4];
    const uint hidden = p[5];
    const uint wide = p[6];
    const uint hc = p[7];
    const uint sg = tp >> 5u;
    const uint lane = tp & 31u;
    const uint h0 = tgid.x * 32u + sg * 8u;
    const uint m0 = tgid.y * 32u;
    if (h0 >= hidden || m0 >= batch) return;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint steps = cols >> 5u;
    const uint stream = lane >> 3u;
    const uint offset = lane & 7u;
    const bool col_live = h0 + offset < hidden && stream < hc;
    threadgroup half *mystage = stage + sg * (2u * 32u * 32u);
    auto at = tensor(x + ulong(m0) * x_ld, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(x_ld)});
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a_first = at.slice<32, 32>(0, 0);
    auto bt_first = tensor(mystage, dextents<int, 2>{32, 32},
                           array<int, 2>{1, 32}).slice<32, 32>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    auto load = [&](uint t, uint buf) {
        const uint row = stream * hidden + h0 + offset;
        const uint kk = t * 32u;
        uint4 w4 = uint4(0u, 0u, 0u, 0u);
        float sc = 0.0f;
        float bi = 0.0f;
        if (col_live && row < rows && kk < cols) {
            w4 = *reinterpret_cast<device const uint4 *>(packed + ulong(row) * words + (kk >> 3u));
            sc = bf16_value(scales[row * groups + kk / group]);
            bi = bf16_value(biases[row * groups + kk / group]);
        }
        threadgroup half *dst = mystage + buf * (32u * 32u) + lane * 32u;
        const half2 sc2 = half2(half(sc), half(sc));
        const half2 bi2 = half2(half(bi), half(bi));
        const uint ws[4] = {w4.x, w4.y, w4.z, w4.w};
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint w = ws[wi];
            const uint p0 = (w & 0xFu) | ((w & 0xF0u) << 12u);
            const uint p1 = ((w >> 8u) & 0xFu) | (((w >> 8u) & 0xF0u) << 12u);
            const uint p2 = ((w >> 16u) & 0xFu) | (((w >> 16u) & 0xF0u) << 12u);
            const uint p3 = ((w >> 24u) & 0xFu) | (((w >> 24u) & 0xF0u) << 12u);
            const half2 o0 = fma(as_type<half2>(p0 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 o1 = fma(as_type<half2>(p1 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 o2 = fma(as_type<half2>(p2 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 o3 = fma(as_type<half2>(p3 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            *reinterpret_cast<threadgroup uint4 *>(dst + wi * 8u) =
                uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
        }
    };
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    load(0u, 0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        if (t + 1u < steps) load(t + 1u, buf ^ 1u);
        auto a0 = at.slice<32, 32>(int(t * 32u), 0);
        auto bt = tensor(mystage + buf * (32u * 32u), dextents<int, 2>{32, 32},
                         array<int, 2>{1, 32});
        auto b0 = bt.slice<32, 32>(0, 0);
        op.run(a0, b0, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *gates = reinterpret_cast<threadgroup float *>(mystage);
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        gates[uint(ids[1]) * 32u + uint(ids[0])] = acc[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint live_rows = min(32u, batch - m0);
    const uint mixes = live_rows * 8u;
    for (uint idx = lane; idx < mixes; idx += 32u) {
        const uint row = idx >> 3u;
        const uint t = idx & 7u;
        const uint h = h0 + t;
        if (h >= hidden) continue;
        const uint m = m0 + row;
        float sum = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (s >= hc) break;
            const float up = gates[row * 32u + s * 8u + t];
            const float gate = 1.0f / (1.0f + exp(-up));
            sum = fma(gate, float(normed[ulong(m) * wide + ulong(s) * hidden + h]), sum);
        }
        const float value = sum * (1.0f / float(hc));
        mixed[ulong(m) * hidden + h] = value;
        mixed_half[ulong(m) * hidden + h] = half(value);
    }
}

kernel void router_topk_tree(device const float *logits [[buffer(0)]],
                             device uint *chosen [[buffer(1)]],
                             device float *wts [[buffer(2)]],
                             device uint *counts [[buffer(3)]],
                             device const uint *spacked [[buffer(4)]],
                             device const ushort *sscales [[buffer(5)]],
                             device const ushort *sbiases [[buffer(6)]],
                             device const float *mixed [[buffer(7)]],
                             device float *shared_scale [[buffer(8)]],
                             constant uint *p [[buffer(9)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[0];
    const uint top_k = p[1];
    const uint rows = p[2];
    const uint hidden = p[3];
    const uint group = p[4];
    const uint row = tgid;
    if (row >= rows) {
        return;
    }
    const uint sw_words = hidden >> 3u;
    const uint sw_wpg = group >> 3u;
    const uint sw_nblocks = sw_words >> 2u;
    const float sacc = q4_span(reinterpret_cast<device const uint4 *>(spacked), sscales, sbiases,
                               mixed + row * hidden, tid, 32u, sw_nblocks, sw_wpg);
    const float slogit = simd_sum(sacc);
    if (tid == 0u) {
        shared_scale[row] = 1.0f / (1.0f + exp(-slogit));
    }
    device const float *src = logits + row * experts;
    float mine[8];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        const uint slot = tid + i * 32u;
        mine[i] = slot < experts ? src[slot] : -1e30f;
    }
    uint picked[8];
    for (uint k = 0; k < top_k; ++k) {
        float best = -1e30f;
        uint best_at = 0xFFFFFFFFu;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const uint slot = tid + i * 32u;
            if (slot >= experts) break;
            const float value = mine[i];
            if (value > best || (value == best && slot < best_at)) {
                best = value;
                best_at = slot;
            }
        }
        for (uint step = 16u; step >= 1u; step >>= 1u) {
            const float other = simd_shuffle_xor(best, step);
            const uint other_at = simd_shuffle_xor(best_at, step);
            if (other > best || (other == best && other_at < best_at)) {
                best = other;
                best_at = other_at;
            }
            if (step == 1u) {
                break;
            }
        }
        const uint winner = simd_shuffle(best_at, 0u);
        if ((winner & 31u) == tid) {
            mine[winner >> 5] = -1e30f;
        }
        picked[k] = winner;
    }
    if (tid < top_k) {
        const uint id = picked[tid];
        chosen[row * top_k + tid] = id;
        atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(counts + id), 1u,
                                  memory_order_relaxed);
    }
    if (tid == 0u) {
        float maximum = -1e30f;
        for (uint k = 0; k < top_k; ++k) {
            maximum = max(maximum, src[picked[k]]);
        }
        float total = 0.0f;
        for (uint k = 0; k < top_k; ++k) {
            total += exp(src[picked[k]] - maximum);
        }
        for (uint k = 0; k < top_k; ++k) {
            wts[row * top_k + k] = exp(src[picked[k]] - maximum) / total;
        }
    }
}

// Router logits with the same per-row lane order as the token router kernel.
// p = [cols, experts, rows, x_ld]
kernel void router_rows_exact(device const float *w [[buffer(0)]],
                              device const float *x [[buffer(1)]],
                              device float *y [[buffer(2)]],
                              constant uint *p [[buffer(3)]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint experts = p[1];
    const uint rows = p[2];
    const uint x_ld = p[3];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint expert = tgid * 4u + warp;
    if (expert >= experts) {
        return;
    }
    const uint quads = cols >> 2u;
    device const float4 *wrow = reinterpret_cast<device const float4 *>(w + ulong(expert) * cols);
    device const float4 *xin[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        xin[r] = reinterpret_cast<device const float4 *>(x + ulong(r) * x_ld);
    }
    float4 acc[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        acc[r] = float4(0.0f);
    }
    uint i = lane;
    for (; i + 96u < quads; i += 128u) {
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint at = i + step * 32u;
            const float4 wv = wrow[at];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                if (r >= rows) break;
                acc[r] += wv * xin[r][at];
            }
        }
    }
    for (; i < quads; i += 32u) {
        const float4 wv = wrow[i];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r >= rows) break;
            acc[r] += wv * xin[r][i];
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        if (r >= rows) break;
        const float total = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
        if (lane == 0u) {
            y[ulong(r) * experts + expert] = total;
        }
    }
}

// Router logits staged through shared activations, same lane order as decode.
// p = [cols, experts, rows, x_ld]
kernel void router_rows_exact_shared(device const float *w [[buffer(0)]],
                                     device const float *x [[buffer(1)]],
                                     device float *y [[buffer(2)]],
                                     constant uint *p [[buffer(3)]],
                                     uint tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint experts = p[1];
    const uint rows = p[2];
    const uint x_ld = p[3];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint expert = tgid * 4u + warp;
    if (expert >= experts) {
        return;
    }
    const uint quads = cols >> 2u;
    const uint chunks = quads >> 5u;
    device const float4 *wrow = reinterpret_cast<device const float4 *>(w + ulong(expert) * cols);
    device const float4 *xin[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        xin[r] = reinterpret_cast<device const float4 *>(x + ulong(r) * x_ld);
    }
    threadgroup float4 xs[8 * 32];
    float4 acc[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        acc[r] = float4(0.0f);
    }
    for (uint c = 0u; c < chunks; ++c) {
        const uint at = c * 32u;
        for (uint idx = tid; idx < 8u * 32u; idx += 128u) {
            const uint r = idx >> 5u;
            const uint col = idx & 31u;
            xs[idx] = r < rows ? xin[r][at + col] : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 wv = wrow[at + lane];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r >= rows) break;
            acc[r] += wv * xs[r * 32u + lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        if (r >= rows) break;
        const float total = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
        if (lane == 0u) {
            y[ulong(r) * experts + expert] = total;
        }
    }
}

// Router logits for short row blocks: each warp multiplies two rows by four experts.
// p = [cols, experts, rows, x_ld]
kernel void router_rows_grouped(device const ushort *w [[buffer(0)]],
                                device const float *x [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                constant uint *p [[buffer(3)]],
                                device uint *counts [[buffer(4)]],
                                device const ushort *spacked [[buffer(5)]],
                                device const ushort *sscales [[buffer(6)]],
                                device const ushort *sbiases [[buffer(7)]],
                                device float *shared_scale [[buffer(8)]],
                                uint tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint experts = p[1];
    const uint rows = p[2];
    const uint x_ld = p[3];
    const uint base_tgs = p[4];
    const uint gate_wpg = p[5] >> 3u;
    if (tgid >= base_tgs) {
        const uint row = tgid - base_tgs;
        if (row >= rows || tid >= 32u) {
            return;
        }
        const uint sw_nblocks = (cols >> 3u) >> 2u;
        const float sacc = q4_span(reinterpret_cast<device const uint4 *>(spacked), sscales, sbiases,
                                   x + ulong(row) * x_ld, tid, 32u, sw_nblocks, gate_wpg);
        const float slogit = simd_sum(sacc);
        if (tid == 0u) {
            shared_scale[row] = 1.0f / (1.0f + exp(-slogit));
        }
        return;
    }
    if (tgid == 0u) {
        for (uint e = tid; e < experts; e += 128u) {
            counts[e] = 0u;
        }
    }
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint groups = experts >> 1u;
    const uint pairs = (rows + 1u) >> 1u;
    const uint wf = tgid * 4u + warp;
    if (wf >= pairs * groups) {
        return;
    }
    const uint pair = wf / groups;
    const uint group = wf - pair * groups;
    const uint row0 = pair * 2u;
    const uint row1 = row0 + 1u;
    const bool has1 = row1 < rows;
    const uint e0 = group * 2u;
    const uint quads = cols >> 2u;
    const device float4 *x0 =
        reinterpret_cast<const device float4 *>(x + ulong(row0) * x_ld);
    const device float4 *x1 =
        reinterpret_cast<const device float4 *>(x + ulong(has1 ? row1 : row0) * x_ld);
    const device ushort4 *w0 =
        reinterpret_cast<const device ushort4 *>(w + ulong(e0) * cols);
    const device ushort4 *w1 = w0 + quads;

    float4 a0[2] = {float4(0.0f), float4(0.0f)};
    float4 a1[2] = {float4(0.0f), float4(0.0f)};
    uint i = lane;
    for (; i + 96u < quads; i += 128u) {
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint at = i + step * 32u;
            const float4 xv0 = x0[at];
            const float4 xv1 = has1 ? x1[at] : float4(0.0f);
            const ushort4 u0 = w0[at];
            const ushort4 u1 = w1[at];
            const float4 v0 = float4(as_type<float>(uint(u0.x) << 16u), as_type<float>(uint(u0.y) << 16u),
                                     as_type<float>(uint(u0.z) << 16u), as_type<float>(uint(u0.w) << 16u));
            const float4 v1 = float4(as_type<float>(uint(u1.x) << 16u), as_type<float>(uint(u1.y) << 16u),
                                     as_type<float>(uint(u1.z) << 16u), as_type<float>(uint(u1.w) << 16u));
            a0[0] += v0 * xv0;
            a0[1] += v1 * xv0;
            a1[0] += v0 * xv1;
            a1[1] += v1 * xv1;
        }
    }
    for (; i < quads; i += 32u) {
        const float4 xv0 = x0[i];
        const float4 xv1 = has1 ? x1[i] : float4(0.0f);
        const ushort4 u0 = w0[i];
        const ushort4 u1 = w1[i];
        const float4 v0 = float4(as_type<float>(uint(u0.x) << 16u), as_type<float>(uint(u0.y) << 16u),
                                 as_type<float>(uint(u0.z) << 16u), as_type<float>(uint(u0.w) << 16u));
        const float4 v1 = float4(as_type<float>(uint(u1.x) << 16u), as_type<float>(uint(u1.y) << 16u),
                                 as_type<float>(uint(u1.z) << 16u), as_type<float>(uint(u1.w) << 16u));
        a0[0] += v0 * xv0;
        a0[1] += v1 * xv0;
        a1[0] += v0 * xv1;
        a1[1] += v1 * xv1;
    }
    #pragma unroll
    for (uint e = 0u; e < 2u; ++e) {
        const float t0 = simd_sum(a0[e].x + a0[e].y + a0[e].z + a0[e].w);
        const float t1 = simd_sum(a1[e].x + a1[e].y + a1[e].z + a1[e].w);
        if (lane == 0u) {
            y[ulong(row0) * experts + e0 + e] = t0;
            if (has1) {
                y[ulong(row1) * experts + e0 + e] = t1;
            }
        }
    }
}

// Converts float rows to half for the half-input dense prefill path.
kernel void f32_to_half_rows(device const float *src [[buffer(0)]],
                             device half *dst [[buffer(1)]],
                             constant uint *p [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    const uint count = p[0];
    if (gid < count) {
        dst[gid] = half(src[gid]);
    }
}
