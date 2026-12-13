#include <metal_stdlib>
using namespace metal;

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
                      device const half *srow,
                      device const half *brow,
                      device const float *x,
                      uint at,
                      uint words_per_group) {
    const uint4 block = wrow[at];
    const uint g = (at << 2) / words_per_group;
    const float scale = float(srow[g]);
    const float bias = float(brow[g]);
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
                     device const half *srow,
                     device const half *brow,
                     device const float *x,
                     uint start,
                     uint stride,
                     uint nblocks,
                     uint words_per_group) {
    float acc = 0.0f;
    uint at = start;
    uint left = nblocks;
    for (; left >= 4u; left -= 4u) {
        acc += q4_block(wrow, srow, brow, x, at, words_per_group);
        acc += q4_block(wrow, srow, brow, x, at + 1u, words_per_group);
        acc += q4_block(wrow, srow, brow, x, at + 2u, words_per_group);
        acc += q4_block(wrow, srow, brow, x, at + 3u, words_per_group);
        at += 4u * stride;
    }
    for (; left > 0u; --left) {
        acc += q4_block(wrow, srow, brow, x, at, words_per_group);
        at += stride;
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
            const half s = scales[(wbase + n0 + n) * groups + k / group];
            const half b = biases[(wbase + n0 + n) * groups + k / group];
            for (uint j = 0; j < 8u; ++j) {
                const half q = half((word >> (4u * j)) & 0xFu);
                w_tile[(word_at * 8u + j) * wstride + n] = q * s + b;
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
    const uint zstride = p[4] * 16u;
    for (uint row0 = tgid.z * 16u; row0 < count; row0 += zstride) {
    const uint valid = min(16u, count - row0);

    const uint tp = local.x;
    const uint sgid = tp >> 5;
    const uint nwidth = 64u;
    // One extra half per row keeps the transposed stores off the same bank.
    const uint wstride = nwidth + 1u;
    const uint mwidth = 16u;
    const uint kstep = 32u;
    const uint n0 = tgid.x * nwidth;
    const uint words = cols >> 3;
    const uint groups = cols / group;
    const uint steps = (cols + kstep - 1u) / kstep;
    const uint wbase = expert * rows;

    threadgroup half w_tile[wstride * kstep];
    threadgroup half x_tile[mwidth * kstep];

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
            const half s = scales[(wbase + n0 + n) * groups + k / group];
            const half b = biases[(wbase + n0 + n) * groups + k / group];
            for (uint j = 0; j < 8u; ++j) {
                const half q = half((word >> (4u * j)) & 0xFu);
                w_tile[(word_at * 8u + j) * wstride + n] = q * s + b;
            }
        }
        // Eight activation values per thread, gathered per assignment row.
        for (uint i = 0; i < 8u; ++i) {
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

    // Two simdgroups split the 64 columns; both cover all 16 rows.
    const uint sn = sgid * 32u;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint t = 0; t < steps; ++t) {
        const uint ks = min(kstep, cols - t * kstep);
        for (uint kk = 0; kk < ks; kk += 8u) {
            simdgroup_half8x8 a[2];
            simdgroup_half8x8 b[4];
            for (uint i = 0; i < 2u; ++i) {
                simdgroup_load(a[i], &x_tile[(i * 8u) * kstep + kk], kstep);
            }
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(b[j], &w_tile[kk * wstride + sn + j * 8u], wstride);
            }
            for (uint i = 0; i < 2u; ++i) {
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

    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(
                acc[i][j],
                &y[(start + row0 + i * 8u) * rows + n0 + sn + j * 8u],
                rows);
        }
    }
    }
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
    const uint mwidth = 16u;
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
            const half s = scales[(wbase + n0 + n) * groups + k / group];
            const half b = biases[(wbase + n0 + n) * groups + k / group];
            for (uint j = 0; j < 8u; ++j) {
                const half q = half((word >> (4u * j)) & 0xFu);
                w_tile[(word_at * 8u + j) * wstride + n] = q * s + b;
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
    const uint x_is_pad = p[3];
    const uint count = counts[expert];
    if (count == 0u) {
        return;
    }
    const uint start = poffsets[expert];
    // Row groups of 32 keep the padding tight when an expert holds few rows.
    const uint zstride = p[4] * 32u;
    for (uint row0 = tgid.z * 32u; row0 < count; row0 += zstride) {
    // Rows past this are padding and never read back.
    const uint valid = min(32u, count - row0);

    const uint tp = local.x;
    const uint sgid = tp >> 5;
    const uint nwidth = 128u;
    // One extra half per row keeps the transposed stores off the same bank.
    const uint wstride = nwidth + 1u;
    const uint mwidth = 32u;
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
        // One row per thread so the whole 16-wide stage arrives as a single load.
        if (tp < nwidth) {
            const uint n = tp;
            uint4 w4 = uint4(0u);
            if (n0 + n < rows && k0 < cols) {
                w4 = *reinterpret_cast<device const uint4 *>(
                    packed + (wbase + n0 + n) * words + (k0 >> 3));
            }
            const half s = scales[(wbase + n0 + n) * groups + k0 / group];
            const half b = biases[(wbase + n0 + n) * groups + k0 / group];
            for (uint j = 0; j < 32u; ++j) {
                const uint bits = (j < 8u) ? w4.x : (j < 16u) ? w4.y : (j < 24u) ? w4.z : w4.w;
                const half q = half((bits >> (4u * (j & 7u))) & 0xFu);
                w_tile[j * wstride + n] = q * s + b;
            }
        }
        // Eight activation values per thread over the short row group.
        for (uint i = 0; i < 8u; ++i) {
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

    // Four simdgroups cover the 32x128 tile as a 1x4 grid of 32x32 corners.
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
            // The group is padded to 32 rows, so every fragment store is in range.
            simdgroup_store(
                acc[i][j],
                &y[(start + row0 + i * 8u) * rows + n0 + sn + j * 8u],
                rows);
        }
    }
    }
}

kernel void moe_gather_q4_n128(device const uint *packed [[buffer(0)]],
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
        // One row per thread so the whole 32-wide stage arrives as a single load.
        if (tp < nwidth) {
            const uint n = tp;
            uint4 w4 = uint4(0u);
            if (n0 + n < rows && k0 < cols) {
                w4 = *reinterpret_cast<device const uint4 *>(
                    packed + (wbase + n0 + n) * words + (k0 >> 3));
            }
            const half s = scales[(wbase + n0 + n) * groups + k0 / group];
            const half b = biases[(wbase + n0 + n) * groups + k0 / group];
            for (uint j = 0; j < 32u; ++j) {
                const uint bits = (j < 8u) ? w4.x : (j < 16u) ? w4.y : (j < 24u) ? w4.z : w4.w;
                const half q = half((bits >> (4u * (j & 7u))) & 0xFu);
                w_tile[j * wstride + n] = q * s + b;
            }
        }
        // Eight activation values per thread, gathered per assignment row.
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

// Double-buffered 64x128 tile for the routed pass, mirrors the dense k32d tile.
kernel void moe_gather_q4_n128_k32d(device const uint *packed [[buffer(0)]],
                                   device const half *scales [[buffer(1)]],
                                   device const half *biases [[buffer(2)]],
                                   device const float *x [[buffer(3)]],
                                   device float *y [[buffer(4)]],
                                   device const uint *poffsets [[buffer(5)]],
                                   device const uint *counts [[buffer(6)]],
                                   device const uint *assign [[buffer(7)]],
                                   constant uint *p [[buffer(8)]],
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
    const uint mwidth = 64u;
    const uint kstep = 32u;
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
            half sr[4] = {0.0h, 0.0h, 0.0h, 0.0h};
            half br[4] = {0.0h, 0.0h, 0.0h, 0.0h};
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                // A short tail group past the expert's rows stays zero.
                if (n0 + nb + i < rows && k0 + kb < cols) {
                    wr[i] = packed[(wbase + n0 + nb + i) * words + word];
                    sr[i] = scales[(wbase + n0 + nb + i) * groups + gidx];
                    br[i] = biases[(wbase + n0 + nb + i) * groups + gidx];
                }
            }
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                threadgroup half4 *dst = reinterpret_cast<threadgroup half4 *>(
                    &w_tile[buf * wstride * kstep + (kb + j) * wstride + nb]);
                dst->x = half((wr[0] >> (4u * j)) & 0xFu) * sr[0] + br[0];
                dst->y = half((wr[1] >> (4u * j)) & 0xFu) * sr[1] + br[1];
                dst->z = half((wr[2] >> (4u * j)) & 0xFu) * sr[2] + br[2];
                dst->w = half((wr[3] >> (4u * j)) & 0xFu) * sr[3] + br[3];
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

// ---------------------------------------------------------------------------
// Chunk-wide helpers: every kernel below works on `rows` token rows at once,
// so one weight read feeds the whole prefill chunk.
// ---------------------------------------------------------------------------

// Root-mean-square norm over `copies` slices of one token row.
// p = [group, eps bits, copies, rows, do_add]
kernel void rmsnorm_rows(device float *x [[buffer(0)]],
                         device const float *w [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         device half *out_half [[buffer(3)]],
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
    const uint row = tgid / copies;
    const uint copy = tgid - row * copies;
    if (row >= rows) {
        return;
    }
    const uint quads = group >> 2;
    const uint rem = group & 3u;
    device float4 *x4 = reinterpret_cast<device float4 *>(x + (row * copies + copy) * group);
    device const float4 *w4 = reinterpret_cast<device const float4 *>(w + copy * group);
    device float4 *out4 = reinterpret_cast<device float4 *>(out + (row * copies + copy) * group);
    device half4 *half4_out = reinterpret_cast<device half4 *>(out_half + (row * copies + copy) * group);
    device const float4 *res4 = reinterpret_cast<device const float4 *>(residual + row * group);
    // Each copy scales the same branch output by its own injection factor.
    const float coef = do_add != 0u ? inject[row * copies + copy] : 0.0f;
    float4 acc = float4(0.0f);
    for (uint i = tid; i < quads; i += lsize) {
        float4 value = x4[i];
        if (do_add != 0u) {
            value += res4[i] * coef;
            x4[i] = value;
        }
        acc += value * value;
    }
    float sum = acc.x + acc.y + acc.z + acc.w;
    if (tid < rem) {
        const uint at = quads * 4u + tid;
        float value = x[((row * copies + copy) * group) + at];
        if (do_add != 0u) {
            value += residual[row * group + at] * coef;
            x[((row * copies + copy) * group) + at] = value;
        }
        sum += value * value;
    }
    const float scale = rsqrt(group_sum(sum, shared, tid, lsize) / float(group) + eps);
    for (uint i = tid; i < quads; i += lsize) {
        const float4 value = x4[i];
        const float4 scaled = value * scale * w4[i];
        out4[i] = scaled;
        half4_out[i] = half4(scaled);
    }
    if (tid < rem) {
        const uint at = quads * 4u + tid;
        const float value = x[((row * copies + copy) * group) + at] * scale * w[copy * group + at];
        out[((row * copies + copy) * group) + at] = value;
        out_half[((row * copies + copy) * group) + at] = half(value);
    }
}

// Splits the 260 hyper rows into the silu gate and the injection scales.
// p = [rows, ld, lowrank, hc]
kernel void hyper_post(device const float *down [[buffer(0)]],
                       device float *up [[buffer(1)]],
                       device float *inject [[buffer(2)]],
                       device const uint *p [[buffer(3)]],
                       uint tgid [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint ld = p[1];
    const uint lowrank = p[2];
    const uint hc = p[3];
    const uint inject_rows = p[4];
    const uint row = tgid;
    if (row >= rows) {
        return;
    }
    for (uint at = tid; at < lowrank + inject_rows; at += 128u) {
        const float value = down[row * ld + at] * (1.0f / float(hc));
        if (at < lowrank) {
            up[row * lowrank + at] = value / (1.0f + exp(-value));
        } else {
            inject[row * hc + (at - lowrank)] = 2.0f / (1.0f + exp(-value));
        }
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
                            device half *out_half [[buffer(4)]],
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
        out_half[base + index] = half(gated);
    }
}

// F32 router logits for every row: w is [experts][cols], x is [rows][x_ld].
// p = [cols, experts, rows, x_ld]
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
                              device const half *scales [[buffer(1)]],
                              device const half *biases [[buffer(2)]],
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
                      device const half *scales [[buffer(1)]],
                      device const half *biases [[buffer(2)]],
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
    const device half *srow = scales + v * groups;
    const device half *brow = biases + v * groups;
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
                       device const half *scales [[buffer(1)]],
                       device const half *biases [[buffer(2)]],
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
    const device half *srow = scales + v * groups;
    const device half *brow = biases + v * groups;
    const uint nrows = min(8u, batch - m0);
    float acc[8];
    for (uint r = 0; r < 8u; ++r) {
        acc[r] = 0.0f;
    }
    // One block at a time, four in flight while the tail lasts.
    auto do_block = [&](uint idx) {
        const uint4 block = wrow[idx];
        const uint g = (idx << 2) / words_per_group;
        const float scale = float(srow[g]);
        const float bias = float(brow[g]);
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
    out[row * width + index] = (g / (1.0f + exp(-g))) * up[row * width + index] * factor;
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
                       uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[0];
    const uint pad = p[1];
    threadgroup uint exact[256];
    threadgroup uint wide[256];
    if (tid < experts) {
        exact[tid] = counts[tid];
        wide[tid] = ((counts[tid] + pad - 1u) / pad) * pad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Hillis-Steele over 256 entries, small enough to keep one block.
    for (uint step = 1u; step < experts; step <<= 1u) {
        uint a = 0u;
        uint b = 0u;
        if (tid >= step) {
            a = exact[tid - step];
            b = wide[tid - step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= step) {
            exact[tid] += a;
            wide[tid] += b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < experts) {
        offsets[tid + 1] = exact[tid];
        padded[tid + 1] = wide[tid];
    }
    if (tid == 0u) {
        offsets[0] = 0u;
        padded[0] = 0u;
        cursor[experts] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < experts) {
        cursor[tid] = offsets[tid];
    }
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
    if (tid >= rows * top_k) {
        return;
    }
    const uint row = tid / top_k;
    const uint j = tid - row * top_k;
    const uint expert = chosen[tid];
    const uint exact = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(cursor + expert), 1u, memory_order_relaxed);
    // Convert the exact position inside the expert to its padded tile row.
    const uint wide = padded[expert] + (exact - offsets[expert]);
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
    out[at] = (g / (1.0f + exp(-g))) * up[at] * pw[pad];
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
    const uint row = tgid;
    if (row >= rows) {
        return;
    }
    const uint quads = hidden_width >> 2;
    // The residual is already folded into the hc copies below, so nothing else reads it.
    for (uint quad = tid; quad < quads; quad += lsize) {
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

// Per-row q/k norm and rope over a whole chunk, one threadgroup per head.
// p = [head_dim, rotary, theta, kv_dim, heads, q_stride]
kernel void q4_attn_qkv_rows(device const float *q [[buffer(0)]],
                             device const float *qw [[buffer(1)]],
                             device float *qn [[buffer(2)]],
                             device const float *k [[buffer(3)]],
                             device const float *v [[buffer(4)]],
                             device const float *kw [[buffer(5)]],
                             device float *keys [[buffer(6)]],
                             device float *values [[buffer(7)]],
                             device const uint *p [[buffer(8)]],
                             device const uint *positions [[buffer(9)]],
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
    const uint slot = tgid.y;
    const uint position = positions[row];
    const uint half_dim = rotary / 2;
    const uint q_width = heads * head_dim;
    // Query heads first, then the two KV heads share the same rotation.
    if (slot < heads) {
        device const float *src = q + row * q_stride + slot * head_dim * 2;
        device float *dst = qn + row * q_width + slot * head_dim;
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
    const uint head = slot - heads;
    device const float *ksrc = k + row * kv_dim + head * head_dim;
    device float *kdst = keys + position * kv_dim + head * head_dim;
    float sum = 0.0f;
    for (uint index = tid; index < head_dim; index += 256u) {
        sum += ksrc[index] * ksrc[index];
    }
    const float scale = rsqrt(group_sum(sum, shared, tid, 256u) / float(head_dim) + 1e-6f);
    for (uint index = tid; index < head_dim; index += 256u) {
        kdst[index] = ksrc[index] * scale * kw[index];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < half_dim) {
        const float inv = powr(theta, float(2 * tid) / float(rotary));
        const float angle = float(position) / inv;
        const float sine = sin(angle);
        const float cosine = cos(angle);
        const float first = kdst[tid];
        const float second = kdst[tid + half_dim];
        kdst[tid] = first * cosine - second * sine;
        kdst[tid + half_dim] = second * cosine + first * sine;
    }
    device const float *vsrc = v + row * kv_dim + head * head_dim;
    device float *vdst = values + position * kv_dim + head * head_dim;
    for (uint index = tid; index < head_dim; index += 256u) {
        vdst[index] = vsrc[index];
    }
}

// Causal softmax for every row at once, one threadgroup per row and head.
// p = [head_dim, heads, kv_heads, kv_dim, qn_stride, q_width, gate_stride]
// Eight warps split positions, and eight rows share one key and value read.
kernel void q4_attn_decode_rows(device const float *query_in [[buffer(0)]],
                                device const float *gate_in [[buffer(1)]],
                                device const float *keys [[buffer(2)]],
                                device const float *values [[buffer(3)]],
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
        const device float4 *k4 = reinterpret_cast<const device float4 *>(
            keys + position * kv_dim + kv_head * head_dim + lane * wide);
        const device float4 *w4 = reinterpret_cast<const device float4 *>(
            values + position * kv_dim + kv_head * head_dim + lane * wide);
        const float4 k0 = k4[0];
        const float4 k1 = k4[1];
        const float4 v0 = w4[0];
        const float4 v1 = w4[1];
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
