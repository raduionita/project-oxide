// Affine 4-bit GEMM for prefill (M >= 32).
//
// The GEMV kernel reads every weight once per token; at M >= 32 that is no
// longer the right shape, because the same weight is needed by 32 or more rows
// of activations. This kernel tiles the output 32 (M) x 32 (N), stages one
// 32-value K slice of weights and activations in threadgroup memory, and lets
// every thread reuse the tile from there.
//
// The staging is **double buffered**: while a threadgroup computes the dot
// product for tile `t`, the loads for tile `t + 1` have already been issued into
// the other buffer. Metal issues loads asynchronously, so putting them before
// the arithmetic is what hides the latency; the single barrier at the end of the
// iteration both publishes the next tile and retires the one just consumed.
//
// Threadgroup memory is 2 buffers x 2 tiles x 32 x 32 floats = 16 KiB, exactly
// the static limit. Dequantization happens once per tile element (not once per
// output), which is the entire point of the tiling.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Source scales and biases are BF16; widen with a bit shift, never F16 rounding.
inline float bf16_value(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

constant uint kTile = 32;

kernel void gemm_q4(device const uint *packed [[buffer(0)]],
                    device const half *scales [[buffer(1)]],
                    device const half *biases [[buffer(2)]],
                    device const float *x [[buffer(3)]],
                    device float *y [[buffer(4)]],
                    constant uint &cols [[buffer(5)]],
                    constant uint &group [[buffer(6)]],
                    constant uint &rows [[buffer(7)]],
                    constant uint &batch [[buffer(8)]],
                    uint2 tgid [[threadgroup_position_in_grid]],
                    uint2 tp [[thread_position_in_threadgroup]]) {
    const uint n0 = tgid.x * kTile;
    const uint m0 = tgid.y * kTile;

    // One thread per tile element: row `tp.x / 32`, column `tp.x % 32`.
    const uint tid = tp.x;
    const uint tile_row = tid / kTile;
    const uint tile_col = tid % kTile;
    const uint n = n0 + tile_col;
    const uint m = m0 + tile_row;

    const uint words = cols >> 3;
    const uint tiles = (cols + kTile - 1) / kTile;

    threadgroup float w_tile[2][kTile * kTile];
    threadgroup float x_tile[2][kTile * kTile];

    // Issues the loads for K tile `t` into buffer `buf`. No barrier here: the
    // point is that these loads are in flight while the previous tile computes.
    auto load = [&](uint t, uint buf) {
        const uint k0 = t * kTile;
        const uint k = k0 + tile_row;
        float w = 0.0f;
        if (n < rows && k < cols) {
            const uint word = packed[n * words + (k >> 3)];
            const float q = float((word >> (4 * (k & 7))) & 0xFu);
            const uint g = (n * cols + k) / group;
            w = q * float(scales[g]) + float(biases[g]);
        }
        w_tile[buf][tile_row * kTile + tile_col] = w;

        const uint kx = k0 + tile_col;
        float xv = 0.0f;
        if (m < batch && kx < cols) {
            xv = x[m * cols + kx];
        }
        x_tile[buf][tile_row * kTile + tile_col] = xv;
    };

    load(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint t = 0; t < tiles; ++t) {
        const uint cur = t & 1u;
        if (t + 1 < tiles) {
            // Issued before the arithmetic below so the memory system works
            // while this tile is reduced.
            load(t + 1, 1u - cur);
        }

        const uint k0 = t * kTile;
        const uint steps = min(kTile, cols - k0);
        for (uint kk = 0; kk < steps; ++kk) {
            acc += w_tile[cur][kk * kTile + tile_col] * x_tile[cur][tile_row * kTile + kk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n < rows && m < batch) {
        y[m * rows + n] = acc;
    }
}

kernel void gemm_q4_bf16(device const uint *packed [[buffer(0)]],
                    device const ushort *scales [[buffer(1)]],
                    device const ushort *biases [[buffer(2)]],
                    device const float *x [[buffer(3)]],
                    device float *y [[buffer(4)]],
                    constant uint &cols [[buffer(5)]],
                    constant uint &group [[buffer(6)]],
                    constant uint &rows [[buffer(7)]],
                    constant uint &batch [[buffer(8)]],
                    uint2 tgid [[threadgroup_position_in_grid]],
                    uint2 tp [[thread_position_in_threadgroup]]) {
    const uint n0 = tgid.x * kTile;
    const uint m0 = tgid.y * kTile;

    // One thread per tile element: row `tp.x / 32`, column `tp.x % 32`.
    const uint tid = tp.x;
    const uint tile_row = tid / kTile;
    const uint tile_col = tid % kTile;
    const uint n = n0 + tile_col;
    const uint m = m0 + tile_row;

    const uint words = cols >> 3;
    const uint tiles = (cols + kTile - 1) / kTile;

    threadgroup float w_tile[2][kTile * kTile];
    threadgroup float x_tile[2][kTile * kTile];

    // Issues the loads for K tile `t` into buffer `buf`. No barrier here: the
    // point is that these loads are in flight while the previous tile computes.
    auto load = [&](uint t, uint buf) {
        const uint k0 = t * kTile;
        const uint k = k0 + tile_row;
        float w = 0.0f;
        if (n < rows && k < cols) {
            const uint word = packed[n * words + (k >> 3)];
            const float q = float((word >> (4 * (k & 7))) & 0xFu);
            const uint g = (n * cols + k) / group;
            w = q * bf16_value(scales[g]) + bf16_value(biases[g]);
        }
        w_tile[buf][tile_row * kTile + tile_col] = w;

        const uint kx = k0 + tile_col;
        float xv = 0.0f;
        if (m < batch && kx < cols) {
            xv = x[m * cols + kx];
        }
        x_tile[buf][tile_row * kTile + tile_col] = xv;
    };

    load(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint t = 0; t < tiles; ++t) {
        const uint cur = t & 1u;
        if (t + 1 < tiles) {
            // Issued before the arithmetic below so the memory system works
            // while this tile is reduced.
            load(t + 1, 1u - cur);
        }

        const uint k0 = t * kTile;
        const uint steps = min(kTile, cols - k0);
        for (uint kk = 0; kk < steps; ++kk) {
            acc += w_tile[cur][kk * kTile + tile_col] * x_tile[cur][tile_row * kTile + kk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n < rows && m < batch) {
        y[m * rows + n] = acc;
    }
}

// 4-bit GEMM on the fp16 matrix units, 128x64 output tile per threadgroup.
//
// Eight simdgroups tile the output as a 4x2 grid of 32x32 corners, sixteen
// accumulators each, so a weight slice feeds 128 activation rows instead of 64
// and every weight element is read half as often. Two 16-wide K stages ride at
// once so the next load overlaps the multiply inside the 16 KiB static limit.
kernel void gemm_q4_simd(device const uint *packed [[buffer(0)]],
                         device const half *scales [[buffer(1)]],
                         device const half *biases [[buffer(2)]],
                         device const float *x [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         constant uint &cols [[buffer(5)]],
                         constant uint &group [[buffer(6)]],
                         constant uint &rows [[buffer(7)]],
                         constant uint &batch [[buffer(8)]],
                         constant uint &ld [[buffer(9)]],
                         constant uint &x_ld [[buffer(10)]],
                         constant uint &kspan [[buffer(11)]],
                         constant uint &kstride [[buffer(12)]],
                         uint3 tgid [[threadgroup_position_in_grid]],
                         uint3 local [[thread_position_in_threadgroup]]) {
    // Metal rejects mixed-width built-ins, so the lane comes from the x index.
    const uint tp = local.x;
    const uint sgid = tp >> 5;
    const uint nwidth = 64u;
    // One extra half per row keeps the transposed stores off the same bank.
    const uint wstride = nwidth + 1u;
    const uint mwidth = 128u;
    const uint kstep = 16u;
    const uint n0 = tgid.x * nwidth;
    const uint m0 = tgid.y * mwidth;
    const uint words = cols >> 3;
    const uint groups = cols / group;
    // One grid layer per K slice; span zero means the whole reduction.
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1) / kstep;

    // Two 16-wide K stages ride at once so the next load overlaps the multiply.
    threadgroup half w_tile[2][wstride * kstep];
    threadgroup half x_tile[2][mwidth * kstep];

    auto load = [&](uint t, uint buf) {
        const uint k0 = begin + t * kstep;
        // One 8-byte load brings both packed words of a row's 16 K values.
        if (tp < nwidth) {
            const uint n = tp;
            uint2 w2 = uint2(0u, 0u);
            half s = half(0.0);
            half b = half(0.0);
            if (n0 + n < rows && k0 < finish) {
                w2 = *reinterpret_cast<device const uint2 *>(packed + (n0 + n) * words + (k0 >> 3));
                s = scales[(n0 + n) * groups + k0 / group];
                b = biases[(n0 + n) * groups + k0 / group];
            }
            for (uint j = 0; j < 16u; ++j) {
                const uint word = j < 8u ? w2.x : w2.y;
                const half q = half((word >> (4u * (j & 7u))) & 0xFu);
                // Stage weights transposed, [K][N], so the fragment load needs no shuffle.
                w_tile[buf][j * wstride + n] = q * s + b;
            }
        }
        // Eight activation values per thread fill the 128x16 tile.
        for (uint i = 0; i < 8u; ++i) {
            const uint at = tp + i * 256u;
            const uint m = at >> 4;
            const uint kk = at & 15u;
            half v = half(0.0);
            if (m0 + m < batch && k0 + kk < finish) {
                v = half(x[(m0 + m) * x_ld + k0 + kk]);
            }
            x_tile[buf][m * kstep + kk] = v;
        }
    };

    load(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sm = (sgid >> 1) * 32u;
    const uint sn = (sgid & 1u) * 32u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint t = 0; t < steps; ++t) {
        const uint buf = t & 1u;
        // The next stage streams in while this one multiplies.
        if (t + 1u < steps) {
            load(t + 1u, buf ^ 1u);
        }
        for (uint kk = 0; kk < kstep; kk += 8u) {
            simdgroup_half8x8 a[4];
            simdgroup_half8x8 b[4];
            for (uint i = 0; i < 4u; ++i) {
                simdgroup_load(a[i], &x_tile[buf][(sm + i * 8u) * kstep + kk], kstep);
            }
            for (uint j = 0; j < 4u; ++j) {
                // Weights are staged [K][N], so the fragment loads straight.
                simdgroup_load(b[j], &w_tile[buf][kk * wstride + sn + j * 8u], wstride);
            }
            for (uint i = 0; i < 4u; ++i) {
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            // Both tails are ragged here, so a fragment may run past the tile.
            if (m0 + sm + i * 8u >= batch || n0 + sn + j * 8u >= ld) {
                continue;
            }
            device float *out = y + tgid.z * kstride + (m0 + sm + i * 8u) * ld + n0 + sn + j * 8u;
            simdgroup_store(acc[i][j], out, ld);
        }
    }
}

// Same reduction on a 64-row by 128-column tile: half the rows stage half the
// activations, and the wider column tile reads each activation row twice.
kernel void gemm_q4_m64n128(device const uint *packed [[buffer(0)]],
                            device const half *scales [[buffer(1)]],
                            device const half *biases [[buffer(2)]],
                            device const float *x [[buffer(3)]],
                            device float *y [[buffer(4)]],
                            constant uint &cols [[buffer(5)]],
                            constant uint &group [[buffer(6)]],
                            constant uint &rows [[buffer(7)]],
                            constant uint &batch [[buffer(8)]],
                            constant uint &ld [[buffer(9)]],
                            constant uint &x_ld [[buffer(10)]],
                            constant uint &kspan [[buffer(11)]],
                            constant uint &kstride [[buffer(12)]],
                            uint3 tgid [[threadgroup_position_in_grid]],
                            uint3 local [[thread_position_in_threadgroup]]) {
    // Metal rejects mixed-width built-ins, so the lane comes from the x index.
    const uint tp = local.x;
    const uint sgid = tp >> 5;
    const uint nwidth = 128u;
    // One extra half per row keeps the transposed stores off the same bank.
    const uint wstride = nwidth + 1u;
    const uint mwidth = 64u;
    const uint kstep = 16u;
    const uint n0 = tgid.x * nwidth;
    const uint m0 = tgid.y * mwidth;
    const uint words = cols >> 3;
    const uint groups = cols / group;
    // One grid layer per K slice; span zero means the whole reduction.
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1) / kstep;

    // Two 16-wide K stages ride at once so the next load overlaps the multiply.
    threadgroup half w_tile[2][wstride * kstep];
    threadgroup half x_tile[2][mwidth * kstep];

    auto load = [&](uint t, uint buf) {
        const uint k0 = begin + t * kstep;
        // One 8-byte load brings both packed words of a row's 16 K values.
        if (tp < nwidth) {
            const uint n = tp;
            uint2 w2 = uint2(0u, 0u);
            half s = half(0.0);
            half b = half(0.0);
            if (n0 + n < rows && k0 < finish) {
                w2 = *reinterpret_cast<device const uint2 *>(packed + (n0 + n) * words + (k0 >> 3));
                s = scales[(n0 + n) * groups + k0 / group];
                b = biases[(n0 + n) * groups + k0 / group];
            }
            for (uint j = 0; j < 16u; ++j) {
                const uint word = j < 8u ? w2.x : w2.y;
                const half q = half((word >> (4u * (j & 7u))) & 0xFu);
                // Stage weights transposed, [K][N], so the fragment load needs no shuffle.
                w_tile[buf][j * wstride + n] = q * s + b;
            }
        }
        // Four activation values per thread fill the 64x16 tile.
        for (uint i = 0; i < 4u; ++i) {
            const uint at = tp + i * 256u;
            const uint m = at >> 4;
            const uint kk = at & 15u;
            half v = half(0.0);
            if (m0 + m < batch && k0 + kk < finish) {
                v = half(x[(m0 + m) * x_ld + k0 + kk]);
            }
            x_tile[buf][m * kstep + kk] = v;
        }
    };

    load(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Eight simdgroups sit on a 2x4 grid of 32x32 corners.
    const uint sm = (sgid & 1u) * 32u;
    const uint sn = (sgid >> 1) * 32u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint t = 0; t < steps; ++t) {
        const uint buf = t & 1u;
        // The next stage streams in while this one multiplies.
        if (t + 1u < steps) {
            load(t + 1u, buf ^ 1u);
        }
        for (uint kk = 0; kk < kstep; kk += 8u) {
            simdgroup_half8x8 a[4];
            simdgroup_half8x8 b[4];
            for (uint i = 0; i < 4u; ++i) {
                simdgroup_load(a[i], &x_tile[buf][(sm + i * 8u) * kstep + kk], kstep);
            }
            for (uint j = 0; j < 4u; ++j) {
                // Weights are staged [K][N], so the fragment loads straight.
                simdgroup_load(b[j], &w_tile[buf][kk * wstride + sn + j * 8u], wstride);
            }
            for (uint i = 0; i < 4u; ++i) {
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            // Both tails are ragged here, so a fragment may run past the tile.
            if (m0 + sm + i * 8u >= batch || n0 + sn + j * 8u >= ld) {
                continue;
            }
            device float *out = y + tgid.z * kstride + (m0 + sm + i * 8u) * ld + n0 + sn + j * 8u;
            simdgroup_store(acc[i][j], out, ld);
        }
    }
}

// Same tile as above with a 32-wide K stage, which needs 24 KiB of buffers and so
// asks for dynamic threadgroup memory instead of riding the 16 KiB static cap.
kernel void gemm_q4_m64n128_k32d(device const uint *packed [[buffer(0)]],
                                 device const ushort *scales [[buffer(1)]],
                                 device const ushort *biases [[buffer(2)]],
                                 device const float *x [[buffer(3)]],
                                 device float *y [[buffer(4)]],
                                 constant uint &cols [[buffer(5)]],
                                 constant uint &group [[buffer(6)]],
                                 constant uint &rows [[buffer(7)]],
                                 constant uint &batch [[buffer(8)]],
                                 constant uint &ld [[buffer(9)]],
                                 constant uint &x_ld [[buffer(10)]],
                                 constant uint &kspan [[buffer(11)]],
                                 constant uint &kstride [[buffer(12)]],
                                 threadgroup half *tile [[threadgroup(0)]],
                                 uint3 tgid [[threadgroup_position_in_grid]],
                                 uint tp [[thread_index_in_threadgroup]]) {
    const uint sgid = tp >> 5u;
    const uint nwidth = 128u;
    // 136 halves is 16 bytes of row padding, so every half4 store inside a row is aligned.
    const uint wstride = 136u;
    const uint mwidth = 64u;
    const uint kstep = 32u;
    const uint n0 = tgid.x * nwidth;
    const uint m0 = tgid.y * mwidth;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1u) / kstep;
    // The two weight stages sit first, then the two activation stages.
    threadgroup half *w_tile = tile;
    threadgroup half *x_tile = tile + 2u * wstride * kstep;

    auto load = [&](uint t, uint buf) {
        const uint k0 = begin + t * kstep;
        // Four output rows over eight k values per thread, so each store is one half4.
        if (tp < 128u) {
            const uint nb = (tp & 31u) * 4u;
            const uint kb = (tp >> 5u) * 8u;
            const uint kk = k0 + kb;
            uint w[4] = {0u, 0u, 0u, 0u};
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (n0 + nb + 3u < rows && kk < finish) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    w[i] = packed[(n0 + nb + i) * words + (kk >> 3u)];
                    s[i] = bf16_value(scales[(n0 + nb + i) * groups + kk / group]);
                    b[i] = bf16_value(biases[(n0 + nb + i) * groups + kk / group]);
                }
            }
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                half4 v;
                v.x = half(float((w[0] >> (4u * j)) & 0xFu) * s[0] + b[0]);
                v.y = half(float((w[1] >> (4u * j)) & 0xFu) * s[1] + b[1]);
                v.z = half(float((w[2] >> (4u * j)) & 0xFu) * s[2] + b[2]);
                v.w = half(float((w[3] >> (4u * j)) & 0xFu) * s[3] + b[3]);
                *reinterpret_cast<threadgroup half4 *>(&w_tile[buf * wstride * kstep + (kb + j) * wstride + nb]) = v;
            }
        }
        // Eight k values of one row per thread, so the activation stage stores half4 too.
        {
            const uint m = tp & 63u;
            const uint kq = (tp >> 6u) * 8u;
            const bool live = m0 + m < batch && k0 + kq < finish;
            const uint at = live ? (m0 + m) * x_ld + k0 + kq : 0u;
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                half4 v = half4(0.0h);
                if (live) {
                    v.x = half(x[at + h * 4u]);
                    v.y = half(x[at + h * 4u + 1u]);
                    v.z = half(x[at + h * 4u + 2u]);
                    v.w = half(x[at + h * 4u + 3u]);
                }
                *reinterpret_cast<threadgroup half4 *>(&x_tile[buf * mwidth * kstep + m * kstep + kq + h * 4u]) = v;
            }
        }
    };

    load(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sm = (sgid & 1u) * 32u;
    const uint sn = (sgid >> 1u) * 32u;
    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        // Issue the next stage before the multiply, so its latency hides behind 64 MMAs.
        if (t + 1u < steps) {
            load(t + 1u, buf ^ 1u);
        }
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4];
            simdgroup_half8x8 b[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(a[i], &x_tile[buf * mwidth * kstep + (sm + i * 8u) * kstep + kk], kstep);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(b[j], &w_tile[buf * wstride * kstep + kk * wstride + sn + j * 8u], wstride);
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (m0 + sm + i * 8u >= batch || n0 + sn + j * 8u >= ld) {
                continue;
            }
            device float *out = y + tgid.z * kstride
                              + (m0 + sm + i * 8u) * ld + n0 + sn + j * 8u;
            simdgroup_store(acc[i][j], out, ld);
        }
    }
}

// Four simdgroups of 32 rows share one 64-column weight stage read straight from K.

// Half-input dense tile: four simdgroups cooperatively cover 64 rows by 64
// columns, each thread dequantizes one column's 32-value half of a K64 stage.
kernel void gemm_q4_splash_m64n64_k64(device const uint *packed [[buffer(0)]],
                                      device const ushort *scales [[buffer(1)]],
                                      device const ushort *biases [[buffer(2)]],
                                      device float *x [[buffer(3)]],
                                      device float *y [[buffer(4)]],
                                      constant uint &cols [[buffer(5)]],
                                      constant uint &group [[buffer(6)]],
                                      constant uint &rows [[buffer(7)]],
                                      constant uint &batch [[buffer(8)]],
                                      constant uint &ld [[buffer(9)]],
                                      constant uint &x_ld [[buffer(10)]],
                                      constant uint &kspan [[buffer(11)]],
                                      constant uint &kstride [[buffer(12)]],
                                      threadgroup half *stage [[threadgroup(0)]],
                                      uint3 tgid [[threadgroup_position_in_grid]],
                                      uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint nwidth = 64u;
    const uint mwidth = 64u;
    const uint kstep = 64u;
    const uint n0 = tgid.x * nwidth;
    const uint m0 = tgid.y * mwidth;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1u) / kstep;
    const uint ncol = tp & 63u;
    const uint kq = (tp >> 6u) * 32u;
    const uint row = n0 + ncol;
    struct Raw { uint4 w; float sc; float bi; };
    const auto load_raw = [&](uint t) -> Raw {
        const uint kk = begin + t * kstep + kq;
        Raw r{uint4(0u, 0u, 0u, 0u), 0.0f, 0.0f};
        if (row < rows && kk < finish) {
            r.w = *reinterpret_cast<device const uint4 *>(packed + row * words + (kk >> 3u));
            r.sc = bf16_value(scales[row * groups + kk / group]);
            r.bi = bf16_value(biases[row * groups + kk / group]);
        }
        return r;
    };
    const auto dequant = [&](Raw r, uint buf) {
        threadgroup half *dst = &stage[buf * nwidth * kstep + ncol * kstep + kq];
        const half sh = half(r.sc);
        const half bh = half(r.bi);
        const half2 sc2 = half2(sh, sh);
        const half2 bi2 = half2(bh, bh);
        const uint ws[4] = {r.w.x, r.w.y, r.w.z, r.w.w};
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
    Raw raw = load_raw(0u);
    dequant(raw, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), int(mwidth)},
                     array<int, 2>{1, int(x_ld)});
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_first = at.slice<64, 64>(0, 0);
    auto bt_first = tensor(stage, dextents<int, 2>{int(kstep), int(nwidth)},
                           array<int, 2>{1, int(kstep)}).slice<64, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        Raw next = raw;
        if (t + 1u < steps) {
            next = load_raw(t + 1u);
        }
        auto a0 = at.slice<64, 64>(int(begin + t * kstep), 0);
        auto bt_cur = tensor(stage + buf * nwidth * kstep, dextents<int, 2>{int(kstep), int(nwidth)},
                             array<int, 2>{1, int(kstep)});
        auto b0 = bt_cur.slice<64, 64>(0, 0);
        op.run(a0, b0, acc);
        if (t + 1u < steps) {
            dequant(next, buf ^ 1u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        raw = next;
    }
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[tgid.z * kstride + m * ld + n] = acc[i];
        }
    }
}

// Same tile as above with a 64-row stage loaded as one uint4 per column half.
kernel void gemm_q4_splash_m128n64_k64(device const uint *packed [[buffer(0)]],
                                      device const ushort *scales [[buffer(1)]],
                                      device const ushort *biases [[buffer(2)]],
                                      device float *x [[buffer(3)]],
                                      device float *y [[buffer(4)]],
                                      constant uint &cols [[buffer(5)]],
                                      constant uint &group [[buffer(6)]],
                                      constant uint &rows [[buffer(7)]],
                                      constant uint &batch [[buffer(8)]],
                                      constant uint &ld [[buffer(9)]],
                                      constant uint &x_ld [[buffer(10)]],
                                      constant uint &kspan [[buffer(11)]],
                                      constant uint &kstride [[buffer(12)]],
                                      threadgroup half *stage [[threadgroup(0)]],
                                      uint3 tgid [[threadgroup_position_in_grid]],
                                      uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint sgid = tp >> 5u;
    const uint nwidth = 64u;
    const uint mwidth = 128u;
    const uint kstep = 64u;
    const uint n0 = tgid.x * nwidth;
    const uint m0 = tgid.y * mwidth;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1u) / kstep;
    const uint ncol = tp & 63u;
    const uint kq = (tp >> 6u) * 32u;
    const uint row = n0 + ncol;
    struct Raw { uint4 w; float sc; float bi; };
    const auto load_raw = [&](uint t) -> Raw {
        const uint kk = begin + t * kstep + kq;
        Raw r{uint4(0u, 0u, 0u, 0u), 0.0f, 0.0f};
        if (row < rows && kk < finish) {
            r.w = *reinterpret_cast<device const uint4 *>(packed + row * words + (kk >> 3u));
            r.sc = bf16_value(scales[row * groups + kk / group]);
            r.bi = bf16_value(biases[row * groups + kk / group]);
        }
        return r;
    };
    const auto dequant = [&](Raw r, uint buf) {
        threadgroup half *dst = &stage[buf * nwidth * kstep + ncol * kstep + kq];
        const uint ws[4] = {r.w.x, r.w.y, r.w.z, r.w.w};
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint w = ws[wi];
            const uint p0 = (w & 0xFu) | ((w & 0xF0u) << 12u);
            const uint p1 = ((w >> 8u) & 0xFu) | (((w >> 8u) & 0xF0u) << 12u);
            const uint p2 = ((w >> 16u) & 0xFu) | (((w >> 16u) & 0xF0u) << 12u);
            const uint p3 = ((w >> 24u) & 0xFu) | (((w >> 24u) & 0xF0u) << 12u);
            const half2 code0 = as_type<half2>(p0 | 0x64006400u) - half2(1024.0h);
            const half2 code1 = as_type<half2>(p1 | 0x64006400u) - half2(1024.0h);
            const half2 code2 = as_type<half2>(p2 | 0x64006400u) - half2(1024.0h);
            const half2 code3 = as_type<half2>(p3 | 0x64006400u) - half2(1024.0h);
            const float2 f0 = float2(code0);
            const float2 f1 = float2(code1);
            const float2 f2 = float2(code2);
            const float2 f3 = float2(code3);
            threadgroup half2 *dst2 = reinterpret_cast<threadgroup half2 *>(dst + wi * 8u);
            dst2[0] = half2(f0.x * r.sc + r.bi, f0.y * r.sc + r.bi);
            dst2[1] = half2(f1.x * r.sc + r.bi, f1.y * r.sc + r.bi);
            dst2[2] = half2(f2.x * r.sc + r.bi, f2.y * r.sc + r.bi);
            dst2[3] = half2(f3.x * r.sc + r.bi, f3.y * r.sc + r.bi);
        }
    };

    Raw raw = load_raw(0u);
    dequant(raw, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Every simdgroup owns 32 rows of the 128-row tile and shares the weight stage.
    auto at = tensor(x + (m0 + sgid * 32u) * x_ld, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(stage, dextents<int, 2>{int(kstep), int(nwidth)},
                     array<int, 2>{1, int(kstep)});
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a_first = at.slice<64, 32>(0, 0);
    auto b_first = bt.slice<64, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }

    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        Raw next = raw;
        if (t + 1u < steps) {
            next = load_raw(t + 1u);
        }
        auto a0 = at.slice<64, 32>(int(begin + t * kstep), 0);
        auto bt_cur = tensor(stage + buf * nwidth * kstep, dextents<int, 2>{int(kstep), int(nwidth)},
                             array<int, 2>{1, int(kstep)});
        auto b0 = bt_cur.slice<64, 64>(0, 0);
        op.run(a0, b0, acc);
        if (t + 1u < steps) {
            dequant(next, buf ^ 1u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        raw = next;
    }

    // One output row per valid coordinate, guarded at the tile edges.
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + sgid * 32u + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[tgid.z * kstride + m * ld + n] = acc[i];
        }
    }
}

kernel void gemm_q4_row8(device const uint *packed [[buffer(0)]],
                         device const ushort *scales [[buffer(1)]],
                         device const ushort *biases [[buffer(2)]],
                         device const float *x [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         constant uint &cols [[buffer(5)]],
                         constant uint &group [[buffer(6)]],
                         constant uint &rows [[buffer(7)]],
                         constant uint &batch [[buffer(8)]],
                         constant uint &ld [[buffer(9)]],
                         constant uint &x_ld [[buffer(10)]],
                         constant uint &kspan [[buffer(11)]],
                         constant uint &kstride [[buffer(12)]],
                         uint3 tgid [[threadgroup_position_in_grid]],
                         uint3 local [[thread_position_in_threadgroup]]) {
    // Metal rejects mixed-width built-ins, so the lane comes from the x index.
    const uint tp = local.x;
    const uint sgid = tp >> 5;
    const uint nwidth = 128u;
    // One extra half per row keeps the transposed stores off the same bank.
    const uint wstride = nwidth + 1u;
    const uint mwidth = 8u;
    const uint kstep = 32u;
    const uint n0 = tgid.x * nwidth;
    const uint m0 = tgid.y * mwidth;
    const uint words = cols >> 3;
    const uint groups = cols / group;
    // One grid layer per K slice; span zero means the whole reduction.
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1) / kstep;

    threadgroup half w_tile[wstride * kstep];
    threadgroup half x_tile[mwidth * kstep];

    auto load = [&](uint t) {
        const uint k0 = begin + t * kstep;
        // One 16-byte load brings all 32 packed nibbles of a row.
        if (tp < nwidth) {
            const uint n = tp;
            uint4 w4 = uint4(0u, 0u, 0u, 0u);
            float s = 0.0f;
            float b = 0.0f;
            if (n0 + n < rows && k0 < finish) {
                w4 = *reinterpret_cast<device const uint4 *>(packed + (n0 + n) * words + (k0 >> 3));
                s = bf16_value(scales[(n0 + n) * groups + k0 / group]);
                b = bf16_value(biases[(n0 + n) * groups + k0 / group]);
            }
            for (uint j = 0; j < 32u; ++j) {
                const uint word = j < 8u ? w4.x : (j < 16u ? w4.y : (j < 24u ? w4.z : w4.w));
                // Stage weights transposed, [K][N], so the fragment load needs no shuffle.
                w_tile[j * wstride + n] =
                    half(float((word >> (4u * (j & 7u))) & 0xFu) * s + b);
            }
        }
        // Two activation values per thread fill the 8x32 tile.
        for (uint i = 0; i < 2u; ++i) {
            const uint at = tp + i * 128u;
            const uint m = at >> 5;
            const uint kk = at & 31u;
            half v = half(0.0);
            if (m0 + m < batch && k0 + kk < finish) {
                v = half(x[(m0 + m) * x_ld + k0 + kk]);
            }
            x_tile[m * kstep + kk] = v;
        }
    };

    load(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Four simdgroups cover the 128 columns, all of them on the same 8 rows.
    const uint sn = sgid * 32u;
    simdgroup_float8x8 acc[4];
    for (uint j = 0; j < 4u; ++j) {
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint t = 0; t < steps; ++t) {
        const uint ks = min(kstep, finish - begin - t * kstep);
        for (uint kk = 0; kk < ks; kk += 8u) {
            simdgroup_half8x8 a;
            simdgroup_half8x8 b[4];
            simdgroup_load(a, &x_tile[kk], kstep);
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(b[j], &w_tile[kk * wstride + sn + j * 8u], wstride);
            }
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_multiply_accumulate(acc[j], a, b[j], acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1u < steps) {
            load(t + 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint j = 0; j < 4u; ++j) {
        // Narrow outputs make the last tile ragged, so keep each fragment inside `ld`.
        if (n0 + sn + j * 8u >= ld) {
            continue;
        }
        device float *out = y + tgid.z * kstride + m0 * ld + n0 + sn + j * 8u;
        simdgroup_store(acc[j], out, ld);
    }
}

// Sums the split-K partials in slice order so the reduction stays deterministic.
kernel void gemm_q4_reduce(device const float *partial [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant uint *p [[buffer(0)]],
                           uint tid [[thread_position_in_grid]]) {
    const uint slices = p[0];
    const uint count = p[1];
    if (tid >= count) {
        return;
    }
    float sum = 0.0f;
    for (uint s = 0; s < slices; ++s) {
        sum += partial[s * count + tid];
    }
    y[tid] = sum;
}

// Sums split-K partials whose slices are padded to a whole row tile.
// p = [slices, rows, ld, stride]
kernel void gemm_q4_reduce_rows(device const float *partial [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                constant uint *p [[buffer(0)]],
                                uint tid [[thread_position_in_grid]]) {
    const uint slices = p[0];
    const uint rows = p[1];
    const uint ld = p[2];
    const uint stride = p[3];
    if (tid >= rows * ld) {
        return;
    }
    const uint row = tid / ld;
    const uint col = tid - row * ld;
    float sum = 0.0f;
    for (uint s = 0u; s < slices; ++s) {
        sum += partial[s * stride + row * ld + col];
    }
    y[tid] = sum;
}

// Quantized 64x64 tile with M on the fast grid axis.
kernel void gemm_q4_splash_m64n64_k64_mn(device const uint *packed [[buffer(0)]],
                                         device const ushort *scales [[buffer(1)]],
                                         device const ushort *biases [[buffer(2)]],
                                         device float *x [[buffer(3)]],
                                         device float *y [[buffer(4)]],
                                         constant uint &cols [[buffer(5)]],
                                         constant uint &group [[buffer(6)]],
                                         constant uint &rows [[buffer(7)]],
                                         constant uint &batch [[buffer(8)]],
                                         constant uint &ld [[buffer(9)]],
                                         constant uint &x_ld [[buffer(10)]],
                                         constant uint &kspan [[buffer(11)]],
                                         constant uint &kstride [[buffer(12)]],
                                         threadgroup half *stage [[threadgroup(0)]],
                                         uint3 tgid [[threadgroup_position_in_grid]],
                                         uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint nwidth = 64u;
    const uint mwidth = 64u;
    const uint kstep = 64u;
    const uint m0 = tgid.x * mwidth;
    const uint n0 = tgid.y * nwidth;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1u) / kstep;
    const uint ncol = tp & 63u;
    const uint kq = (tp >> 6u) * 32u;
    const uint row = n0 + ncol;
    struct Raw { uint4 w; float sc; float bi; };
    const auto load_raw = [&](uint t) -> Raw {
        const uint kk = begin + t * kstep + kq;
        Raw r{uint4(0u, 0u, 0u, 0u), 0.0f, 0.0f};
        if (row < rows && kk < finish) {
            r.w = *reinterpret_cast<device const uint4 *>(packed + row * words + (kk >> 3u));
            r.sc = bf16_value(scales[row * groups + kk / group]);
            r.bi = bf16_value(biases[row * groups + kk / group]);
        }
        return r;
    };
    const auto dequant = [&](Raw r, uint buf) {
        threadgroup half *dst = &stage[buf * nwidth * kstep + ncol * kstep + kq];
        const uint ws[4] = {r.w.x, r.w.y, r.w.z, r.w.w};
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint w = ws[wi];
            const uint p0 = (w & 0xFu) | ((w & 0xF0u) << 12u);
            const uint p1 = ((w >> 8u) & 0xFu) | (((w >> 8u) & 0xF0u) << 12u);
            const uint p2 = ((w >> 16u) & 0xFu) | (((w >> 16u) & 0xF0u) << 12u);
            const uint p3 = ((w >> 24u) & 0xFu) | (((w >> 24u) & 0xF0u) << 12u);
            const half2 c0 = as_type<half2>(p0 | 0x64006400u) - half2(1024.0h);
            const half2 c1 = as_type<half2>(p1 | 0x64006400u) - half2(1024.0h);
            const half2 c2 = as_type<half2>(p2 | 0x64006400u) - half2(1024.0h);
            const half2 c3 = as_type<half2>(p3 | 0x64006400u) - half2(1024.0h);
            const float2 f0 = float2(c0);
            const float2 f1 = float2(c1);
            const float2 f2 = float2(c2);
            const float2 f3 = float2(c3);
            threadgroup half2 *d2 = reinterpret_cast<threadgroup half2 *>(dst + wi * 8u);
            d2[0] = half2(f0.x * r.sc + r.bi, f0.y * r.sc + r.bi);
            d2[1] = half2(f1.x * r.sc + r.bi, f1.y * r.sc + r.bi);
            d2[2] = half2(f2.x * r.sc + r.bi, f2.y * r.sc + r.bi);
            d2[3] = half2(f3.x * r.sc + r.bi, f3.y * r.sc + r.bi);
        }
    };
    Raw raw = load_raw(0u);
    dequant(raw, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), int(mwidth)},
                     array<int, 2>{1, int(x_ld)});
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_first = at.slice<64, 64>(0, 0);
    auto bt_first = tensor(stage, dextents<int, 2>{int(kstep), int(nwidth)},
                           array<int, 2>{1, int(kstep)}).slice<64, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        Raw next = raw;
        if (t + 1u < steps) {
            next = load_raw(t + 1u);
        }
        auto a0 = at.slice<64, 64>(int(begin + t * kstep), 0);
        auto bt_cur = tensor(stage + buf * nwidth * kstep, dextents<int, 2>{int(kstep), int(nwidth)},
                             array<int, 2>{1, int(kstep)});
        auto b0 = bt_cur.slice<64, 64>(0, 0);
        op.run(a0, b0, acc);
        if (t + 1u < steps) {
            dequant(next, buf ^ 1u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        raw = next;
    }
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[tgid.z * kstride + m * ld + n] = acc[i];
        }
    }
}

// Quantized 64x64 tile with a 128-wide K stage to halve barriers and scale loads.
kernel void gemm_q4_splash_m64n64_k128(device const uint *packed [[buffer(0)]],
                                       device const ushort *scales [[buffer(1)]],
                                       device const ushort *biases [[buffer(2)]],
                                       device float *x [[buffer(3)]],
                                       device float *y [[buffer(4)]],
                                       constant uint &cols [[buffer(5)]],
                                       constant uint &group [[buffer(6)]],
                                       constant uint &rows [[buffer(7)]],
                                       constant uint &batch [[buffer(8)]],
                                       constant uint &ld [[buffer(9)]],
                                       constant uint &x_ld [[buffer(10)]],
                                       constant uint &kspan [[buffer(11)]],
                                       constant uint &kstride [[buffer(12)]],
                                       threadgroup half *stage [[threadgroup(0)]],
                                       uint3 tgid [[threadgroup_position_in_grid]],
                                       uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint nwidth = 64u;
    const uint mwidth = 64u;
    const uint kstep = 128u;
    const uint n0 = tgid.x * nwidth;
    const uint m0 = tgid.y * mwidth;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1u) / kstep;
    const uint ncol = tp & 63u;
    const uint kq = (tp >> 6u) * 64u;
    const uint row = n0 + ncol;
    struct Raw { uint4 w0; uint4 w1; float sc; float bi; };
    const auto load_raw = [&](uint t) -> Raw {
        const uint kk = begin + t * kstep + kq;
        Raw r{uint4(0u, 0u, 0u, 0u), uint4(0u, 0u, 0u, 0u), 0.0f, 0.0f};
        if (row < rows && kk < finish) {
            device const uint4 *src = reinterpret_cast<device const uint4 *>(packed + row * words + (kk >> 3u));
            r.w0 = src[0];
            r.w1 = src[1];
            r.sc = bf16_value(scales[row * groups + kk / group]);
            r.bi = bf16_value(biases[row * groups + kk / group]);
        }
        return r;
    };
    const auto dequant = [&](Raw r, uint buf) {
        threadgroup half *dst = &stage[buf * nwidth * kstep + ncol * kstep + kq];
        const uint ws[8] = {r.w0.x, r.w0.y, r.w0.z, r.w0.w,
                            r.w1.x, r.w1.y, r.w1.z, r.w1.w};
        #pragma unroll
        for (uint wi = 0u; wi < 8u; ++wi) {
            const uint w = ws[wi];
            const uint p0 = (w & 0xFu) | ((w & 0xF0u) << 12u);
            const uint p1 = ((w >> 8u) & 0xFu) | (((w >> 8u) & 0xF0u) << 12u);
            const uint p2 = ((w >> 16u) & 0xFu) | (((w >> 16u) & 0xF0u) << 12u);
            const uint p3 = ((w >> 24u) & 0xFu) | (((w >> 24u) & 0xF0u) << 12u);
            const half2 c0 = as_type<half2>(p0 | 0x64006400u) - half2(1024.0h);
            const half2 c1 = as_type<half2>(p1 | 0x64006400u) - half2(1024.0h);
            const half2 c2 = as_type<half2>(p2 | 0x64006400u) - half2(1024.0h);
            const half2 c3 = as_type<half2>(p3 | 0x64006400u) - half2(1024.0h);
            const float2 f0 = float2(c0);
            const float2 f1 = float2(c1);
            const float2 f2 = float2(c2);
            const float2 f3 = float2(c3);
            threadgroup half2 *d2 = reinterpret_cast<threadgroup half2 *>(dst + wi * 8u);
            d2[0] = half2(f0.x * r.sc + r.bi, f0.y * r.sc + r.bi);
            d2[1] = half2(f1.x * r.sc + r.bi, f1.y * r.sc + r.bi);
            d2[2] = half2(f2.x * r.sc + r.bi, f2.y * r.sc + r.bi);
            d2[3] = half2(f3.x * r.sc + r.bi, f3.y * r.sc + r.bi);
        }
    };
    Raw raw = load_raw(0u);
    dequant(raw, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), int(mwidth)},
                     array<int, 2>{1, int(x_ld)});
    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_first = at.slice<128, 64>(0, 0);
    auto bt_first = tensor(stage, dextents<int, 2>{int(kstep), int(nwidth)},
                           array<int, 2>{1, int(kstep)}).slice<128, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        Raw next = raw;
        if (t + 1u < steps) {
            next = load_raw(t + 1u);
        }
        auto a0 = at.slice<128, 64>(int(begin + t * kstep), 0);
        auto bt_cur = tensor(stage + buf * nwidth * kstep, dextents<int, 2>{int(kstep), int(nwidth)},
                             array<int, 2>{1, int(kstep)});
        auto b0 = bt_cur.slice<128, 64>(0, 0);
        op.run(a0, b0, acc);
        if (t + 1u < steps) {
            dequant(next, buf ^ 1u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        raw = next;
    }
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[tgid.z * kstride + m * ld + n] = acc[i];
        }
    }
}

// Microbenchmark helper: same MPP tile and grid with a preloaded stage and no dequant.
kernel void gemm_q4_m64_mpp_only(device const uint *packed [[buffer(0)]],
                                 device const ushort *scales [[buffer(1)]],
                                 device const ushort *biases [[buffer(2)]],
                                 device float *x [[buffer(3)]],
                                 device float *y [[buffer(4)]],
                                 constant uint &cols [[buffer(5)]],
                                 constant uint &group [[buffer(6)]],
                                 constant uint &rows [[buffer(7)]],
                                 constant uint &batch [[buffer(8)]],
                                 constant uint &ld [[buffer(9)]],
                                 constant uint &x_ld [[buffer(10)]],
                                 constant uint &kspan [[buffer(11)]],
                                 constant uint &kstride [[buffer(12)]],
                                 threadgroup half *stage [[threadgroup(0)]],
                                 uint3 tgid [[threadgroup_position_in_grid]],
                                 uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint nwidth = 64u;
    const uint mwidth = 64u;
    const uint kstep = 64u;
    const uint n0 = tgid.x * nwidth;
    const uint m0 = tgid.y * mwidth;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1u) / kstep;
    for (uint i = tp; i < nwidth * kstep; i += 128u) {
        stage[i] = half(0.0h);
        stage[nwidth * kstep + i] = half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), int(mwidth)},
                     array<int, 2>{1, int(x_ld)});
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_first = at.slice<64, 64>(0, 0);
    auto bt_first = tensor(stage, dextents<int, 2>{int(kstep), int(nwidth)},
                           array<int, 2>{1, int(kstep)}).slice<64, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        auto a0 = at.slice<64, 64>(int(begin + t * kstep), 0);
        auto bt_cur = tensor(stage + buf * nwidth * kstep, dextents<int, 2>{int(kstep), int(nwidth)},
                             array<int, 2>{1, int(kstep)});
        auto b0 = bt_cur.slice<64, 64>(0, 0);
        op.run(a0, b0, acc);
    }
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) y[tgid.z * kstride + m * ld + n] = acc[i];
    }
}

// Microbenchmark helper: MPP tile with half input and no dequant.
kernel void gemm_q4_m64_mpp_only_h(device const uint *packed [[buffer(0)]],
                                   device const ushort *scales [[buffer(1)]],
                                   device const ushort *biases [[buffer(2)]],
                                   device half *x [[buffer(3)]],
                                   device float *y [[buffer(4)]],
                                   constant uint &cols [[buffer(5)]],
                                   constant uint &group [[buffer(6)]],
                                   constant uint &rows [[buffer(7)]],
                                   constant uint &batch [[buffer(8)]],
                                   constant uint &ld [[buffer(9)]],
                                   constant uint &x_ld [[buffer(10)]],
                                   constant uint &kspan [[buffer(11)]],
                                   constant uint &kstride [[buffer(12)]],
                                   threadgroup half *stage [[threadgroup(0)]],
                                   uint3 tgid [[threadgroup_position_in_grid]],
                                   uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint nwidth = 64u;
    const uint mwidth = 64u;
    const uint kstep = 64u;
    const uint n0 = tgid.x * nwidth;
    const uint m0 = tgid.y * mwidth;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1u) / kstep;
    for (uint i = tp; i < nwidth * kstep; i += 128u) {
        stage[i] = half(0.0h);
        stage[nwidth * kstep + i] = half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), int(mwidth)},
                     array<int, 2>{1, int(x_ld)});
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_first = at.slice<64, 64>(0, 0);
    auto bt_first = tensor(stage, dextents<int, 2>{int(kstep), int(nwidth)},
                           array<int, 2>{1, int(kstep)}).slice<64, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        auto a0 = at.slice<64, 64>(int(begin + t * kstep), 0);
        auto bt_cur = tensor(stage + buf * nwidth * kstep, dextents<int, 2>{int(kstep), int(nwidth)},
                             array<int, 2>{1, int(kstep)});
        auto b0 = bt_cur.slice<64, 64>(0, 0);
        op.run(a0, b0, acc);
    }
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) y[tgid.z * kstride + m * ld + n] = acc[i];
    }
}

// 32x32 quantized tile with one simdgroup per output block.
kernel void gemm_q4_m32n32_k32(device const uint *packed [[buffer(0)]],
                               device const ushort *scales [[buffer(1)]],
                               device const ushort *biases [[buffer(2)]],
                               device float *x [[buffer(3)]],
                               device float *y [[buffer(4)]],
                               constant uint &cols [[buffer(5)]],
                               constant uint &group [[buffer(6)]],
                               constant uint &rows [[buffer(7)]],
                               constant uint &batch [[buffer(8)]],
                               constant uint &ld [[buffer(9)]],
                               constant uint &x_ld [[buffer(10)]],
                               constant uint &kspan [[buffer(11)]],
                               constant uint &kstride [[buffer(12)]],
                               threadgroup half *stage [[threadgroup(0)]],
                               uint3 tgid [[threadgroup_position_in_grid]],
                               uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint nwidth = 32u;
    const uint mwidth = 32u;
    const uint kstep = 32u;
    const uint n0 = tgid.y * nwidth;
    const uint m0 = tgid.x * mwidth;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1u) / kstep;
    const uint row = n0 + tp;
    struct Raw { uint4 w; float sc; float bi; };
    const auto load_raw = [&](uint t) -> Raw {
        const uint kk = begin + t * kstep;
        Raw r{uint4(0u, 0u, 0u, 0u), 0.0f, 0.0f};
        if (row < rows && kk < finish) {
            r.w = *reinterpret_cast<device const uint4 *>(packed + row * words + (kk >> 3u));
            r.sc = bf16_value(scales[row * groups + kk / group]);
            r.bi = bf16_value(biases[row * groups + kk / group]);
        }
        return r;
    };
    const auto dequant = [&](Raw r, uint buf) {
        threadgroup half *dst = &stage[buf * nwidth * kstep + tp * kstep];
        const half sh = half(r.sc);
        const half bh = half(r.bi);
        const half2 sc2 = half2(sh, sh);
        const half2 bi2 = half2(bh, bh);
        const uint ws[4] = {r.w.x, r.w.y, r.w.z, r.w.w};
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
    Raw raw = load_raw(0u);
    dequant(raw, 0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), int(mwidth)},
                     array<int, 2>{1, int(x_ld)});
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a_first = at.slice<32, 32>(0, 0);
    auto bt_first = tensor(stage, dextents<int, 2>{int(kstep), int(nwidth)},
                           array<int, 2>{1, int(kstep)}).slice<32, 32>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        Raw next = raw;
        if (t + 1u < steps) {
            next = load_raw(t + 1u);
        }
        auto a0 = at.slice<32, 32>(int(begin + t * kstep), 0);
        auto bt_cur = tensor(stage + buf * nwidth * kstep, dextents<int, 2>{int(kstep), int(nwidth)},
                             array<int, 2>{1, int(kstep)});
        auto b0 = bt_cur.slice<32, 32>(0, 0);
        op.run(a0, b0, acc);
        if (t + 1u < steps) {
            dequant(next, buf ^ 1u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        raw = next;
    }
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[tgid.z * kstride + m * ld + n] = acc[i];
        }
    }
}

// 32x32 quantized tile with one simdgroup per output block.
kernel void gemm_q4_m32n32_k32_h(device const uint *packed [[buffer(0)]],
                               device const ushort *scales [[buffer(1)]],
                               device const ushort *biases [[buffer(2)]],
                               device half *x [[buffer(3)]],
                               device float *y [[buffer(4)]],
                               constant uint &cols [[buffer(5)]],
                               constant uint &group [[buffer(6)]],
                               constant uint &rows [[buffer(7)]],
                               constant uint &batch [[buffer(8)]],
                               constant uint &ld [[buffer(9)]],
                               constant uint &x_ld [[buffer(10)]],
                               constant uint &kspan [[buffer(11)]],
                               constant uint &kstride [[buffer(12)]],
                               threadgroup half *stage [[threadgroup(0)]],
                               uint3 tgid [[threadgroup_position_in_grid]],
                               uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint nwidth = 32u;
    const uint mwidth = 32u;
    const uint kstep = 32u;
    const uint n0 = tgid.y * nwidth;
    const uint m0 = tgid.x * mwidth;
    const uint words = cols >> 3u;
    const uint groups = cols / group;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1u) / kstep;
    const uint row = n0 + tp;
    struct Raw { uint4 w; float sc; float bi; };
    const auto load_raw = [&](uint t) -> Raw {
        const uint kk = begin + t * kstep;
        Raw r{uint4(0u, 0u, 0u, 0u), 0.0f, 0.0f};
        if (row < rows && kk < finish) {
            r.w = *reinterpret_cast<device const uint4 *>(packed + row * words + (kk >> 3u));
            r.sc = bf16_value(scales[row * groups + kk / group]);
            r.bi = bf16_value(biases[row * groups + kk / group]);
        }
        return r;
    };
    const auto dequant = [&](Raw r, uint buf) {
        threadgroup half *dst = &stage[buf * nwidth * kstep + tp * kstep];
        const half sh = half(r.sc);
        const half bh = half(r.bi);
        const half2 sc2 = half2(sh, sh);
        const half2 bi2 = half2(bh, bh);
        const uint ws[4] = {r.w.x, r.w.y, r.w.z, r.w.w};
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
    Raw raw = load_raw(0u);
    dequant(raw, 0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), int(mwidth)},
                     array<int, 2>{1, int(x_ld)});
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a_first = at.slice<32, 32>(0, 0);
    auto bt_first = tensor(stage, dextents<int, 2>{int(kstep), int(nwidth)},
                           array<int, 2>{1, int(kstep)}).slice<32, 32>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        Raw next = raw;
        if (t + 1u < steps) {
            next = load_raw(t + 1u);
        }
        auto a0 = at.slice<32, 32>(int(begin + t * kstep), 0);
        auto bt_cur = tensor(stage + buf * nwidth * kstep, dextents<int, 2>{int(kstep), int(nwidth)},
                             array<int, 2>{1, int(kstep)});
        auto b0 = bt_cur.slice<32, 32>(0, 0);
        op.run(a0, b0, acc);
        if (t + 1u < steps) {
            dequant(next, buf ^ 1u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        raw = next;
    }
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[tgid.z * kstride + m * ld + n] = acc[i];
        }
    }
}
