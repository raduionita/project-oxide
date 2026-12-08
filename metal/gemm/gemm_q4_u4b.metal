// Dense and MoE affine 4-bit GEMMs feeding the source codes straight to the
// matrix units as a packed uint4b operand, folding each 64-group's scale and
// bias in registers after the small K=64 product.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Source scales and biases are BF16; widen with a bit shift, never F16 rounding.
inline float bf16_value(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// Dense GEMM: 32 rows by 32 output columns per simdgroup, four simdgroups per
// threadgroup covering 128 columns. p = [cols, group, rows, batch, ld, x_ld]
kernel void gemm_q4_u4b_m32n32(device uchar *packed [[buffer(0)]],
                               device ushort *scales [[buffer(1)]],
                               device ushort *biases [[buffer(2)]],
                               device half *x [[buffer(3)]],
                               device float *sums [[buffer(4)]],
                               device float *y [[buffer(5)]],
                               constant uint *p [[buffer(6)]],
                               uint3 tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint batch = p[3];
    const uint ld = p[4];
    const uint x_ld = p[5];
    const uint sgid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint n0 = tgid.x * 128u + sgid * 32u;
    const uint m0 = tgid.y * 32u;
    if (group != 64u) {
        return;
    }
    if (n0 >= rows) {
        // Ragged output padding columns stay zero, as the staged kernels did.
        if (n0 < ld) {
            const uint col = n0 + lane;
            if (col < ld) {
                for (uint r = 0u; r < 32u; ++r) {
                    const uint m = m0 + r;
                    if (m < batch) {
                        y[m * ld + col] = 0.0f;
                    }
                }
            }
        }
        return;
    }
    const uint groups = cols / 64u;
    const uint col_base = ((lane & 1u) << 1u) + (((lane >> 3u) & 1u) << 2u);
    const uint row_base = ((lane >> 1u) & 3u) + (((lane >> 4u) & 1u) << 2u);
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto at = tensor(x + ulong(m0) * x_ld, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(x_ld)});
    device uchar *wrow = packed + ulong(n0) * (cols >> 1u);
    auto bt = tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(
        wrow, dextents<int, 2>{int(cols), 32});
    auto a_first = at.slice<64, 32>(0, 0);
    auto b_first = bt.slice<64, 32>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    float cf[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        cf[i] = 0.0f;
    }
    for (uint g = 0u; g < groups; ++g) {
        auto a = at.slice<64, 32>(int(g * 64u), 0);
        auto b = bt.slice<64, 32>(int(g * 64u), 0);
        op.run(a, b, acc);
        float sx[4];
        #pragma unroll
        for (uint ri = 0u; ri < 4u; ++ri) {
            const uint row = m0 + row_base + 8u * ri;
            sx[ri] = sums[ulong(row) * groups + g];
        }
        #pragma unroll
        for (uint ci = 0u; ci < 4u; ++ci) {
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint n = col_base + 8u * ci + j;
                const ulong side = ulong(n0 + n) * groups + g;
                const float s = bf16_value(scales[side]);
                const float b = bf16_value(biases[side]);
                #pragma unroll
                for (uint ri = 0u; ri < 4u; ++ri) {
                    const uint e = ri * 8u + ci * 2u + j;
                    cf[e] = fma(s, acc[e], fma(b, sx[ri], cf[e]));
                }
            }
        }
    }
    #pragma unroll
    for (uint ri = 0u; ri < 4u; ++ri) {
        const uint m = m0 + row_base + 8u * ri;
        if (m >= batch) {
            continue;
        }
        #pragma unroll
        for (uint ci = 0u; ci < 4u; ++ci) {
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint n = n0 + col_base + 8u * ci + j;
                if (n < ld) {
                    const uint e = ri * 8u + ci * 2u + j;
                    y[ulong(m) * ld + n] = cf[e];
                }
            }
        }
    }
}

// Grouped MoE GEMM over 16 padded assignment rows by 64 output columns per
// simdgroup, four simdgroups per threadgroup covering 256 columns.
// p = [cols, group, rows, ztiles]; row tiles are the padded expert rows.
kernel void moe_gemm_q4_u4b_m16n64(device uchar *packed [[buffer(0)]],
                                   device ushort *scales [[buffer(1)]],
                                   device ushort *biases [[buffer(2)]],
                                   device half *x [[buffer(3)]],
                                   device float *sums [[buffer(4)]],
                                   device float *y [[buffer(5)]],
                                   device const uint *padded [[buffer(6)]],
                                   device const uint *counts [[buffer(7)]],
                                   constant uint *p [[buffer(8)]],
                                   uint3 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint group = p[1];
    const uint rows = p[2];
    const uint ztiles = p[3];
    const uint expert = tgid.y;
    const uint count = counts[expert];
    if (count == 0u || group != 64u) {
        return;
    }
    const uint start = padded[expert];
    const uint sgid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint n0 = tgid.x * 256u + sgid * 64u;
    if (n0 >= rows) {
        return;
    }
    const uint groups = cols / 64u;
    const uint col_base = ((lane & 1u) << 1u) + (((lane >> 3u) & 1u) << 2u);
    const uint row_base = ((lane >> 1u) & 3u) + (((lane >> 4u) & 1u) << 2u);
    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    device uchar *wbase = packed + ulong(expert * rows + n0) * (cols >> 1u);
    auto bt = tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(
        wbase, dextents<int, 2>{int(cols), 64});
    auto b_first = bt.slice<64, 64>(0, 0);
    const uint stride = ztiles * 16u;
    for (uint row0 = tgid.z * 16u; row0 < count; row0 += stride) {
        const uint dst_row = start + row0;
        auto at = tensor(x + ulong(dst_row) * cols, dextents<int, 2>{int(cols), 16},
                         array<int, 2>{1, int(cols)});
        auto a_first = at.slice<64, 16>(0, 0);
        auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
        float cf[32];
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            cf[i] = 0.0f;
        }
        for (uint g = 0u; g < groups; ++g) {
            auto a = at.slice<64, 16>(int(g * 64u), 0);
            auto b = bt.slice<64, 64>(int(g * 64u), 0);
            op.run(a, b, acc);
            float sx[2];
            #pragma unroll
            for (uint ri = 0u; ri < 2u; ++ri) {
                const uint row = dst_row + row_base + 8u * ri;
                sx[ri] = sums[ulong(row) * groups + g];
            }
            #pragma unroll
            for (uint ci = 0u; ci < 8u; ++ci) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    const uint n = col_base + 8u * ci + j;
                    const ulong side = ulong(expert * rows + n0 + n) * groups + g;
                    const float s = bf16_value(scales[side]);
                    const float b = bf16_value(biases[side]);
                    #pragma unroll
                    for (uint ri = 0u; ri < 2u; ++ri) {
                        const uint e = ri * 16u + ci * 2u + j;
                        cf[e] = fma(s, acc[e], fma(b, sx[ri], cf[e]));
                    }
                }
            }
        }
        #pragma unroll
        for (uint ri = 0u; ri < 2u; ++ri) {
            const uint row = dst_row + row_base + 8u * ri;
            #pragma unroll
            for (uint ci = 0u; ci < 8u; ++ci) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    const uint n = n0 + col_base + 8u * ci + j;
                    const uint e = ri * 16u + ci * 2u + j;
                    y[ulong(row) * rows + n] = cf[e];
                }
            }
        }
    }
}

// Grouped MoE GEMM staging each chunk's packed weight rows and group
// coefficients in threadgroup memory. Four simdgroups cover 256 output
// columns; each K chunk holds two 64-value groups.
// p = [cols, group, rows]
kernel void moe_gemm_q4_staged_m16n64(device uchar *packed [[buffer(0)]],
               device ushort *scales [[buffer(1)]],
               device ushort *biases [[buffer(2)]],
               device half *x [[buffer(3)]],
               device float *sums [[buffer(4)]],
               device float *y [[buffer(5)]],
               device const uint *padded [[buffer(6)]],
               device const uint *counts [[buffer(7)]],
               constant uint *p [[buffer(8)]],
               device const uint *tiles [[buffer(9)]],
               threadgroup uchar *stage [[threadgroup(0)]],
               uint3 tgid [[threadgroup_position_in_grid]],
               uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint rows = p[2];
    const uint xtiles = p[3];
    const uint flat = tgid.x;
    const uint tx = flat % xtiles;
    const uint tile = tiles[flat / xtiles];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (row0 >= count) return;
    const uint start = padded[expert];
    const uint sgid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint n0 = tx * 256u + sgid * 64u;
    if (n0 >= rows) return;
    const uint groups = cols / 64u;
    const uint col_base = ((lane & 1u) << 1u) + (((lane >> 3u) & 1u) << 2u);
    const uint row_base = ((lane >> 1u) & 3u) + (((lane >> 4u) & 1u) << 2u);
    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    device uchar *wbase = packed + ulong(expert * rows + n0) * (cols >> 1u);
    device const ushort *sbase = scales + ulong(expert * rows + n0) * groups;
    device const ushort *bbase = biases + ulong(expert * rows + n0) * groups;
    threadgroup uchar *mystage = stage + sgid * (64u * 64u);
    threadgroup uint4 *s4 = reinterpret_cast<threadgroup uint4 *>(mystage);
    threadgroup uint *side = reinterpret_cast<threadgroup uint *>(stage + 16384u);
    {
        const uint dst_row = start + row0;
        auto at = tensor(x + ulong(dst_row) * cols, dextents<int, 2>{int(cols), 16},
                         array<int, 2>{1, int(cols)});
        auto a_first = at.slice<64, 16>(0, 0);
        auto b_first = tensor<threadgroup uint4b_format, dextents<int, 2>, tensor_inline>(
            mystage, dextents<int, 2>{128, 64}).slice<64, 64>(0, 0);
        auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
        float cf[32];
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) cf[i] = 0.0f;
        const uint chunks = cols / 128u;
        for (uint kc = 0u; kc < chunks; ++kc) {
            #pragma unroll
            for (uint it=0u; it<8u; ++it) {
                const uint row = it * 8u + (lane >> 2u);
                const uint part = lane & 3u;
                const uint4 v = *reinterpret_cast<device const uint4 *>(
                    wbase + ulong(row) * (cols >> 1u) + ulong(kc) * 64u + part * 16u);
                s4[row * 4u + part] = v;
            }
            // Two scale/bias groups per column, packed into one word per group.
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const uint local = lane + r * 32u;
                const ulong at = ulong(local) * groups + kc * 2u;
                const uint sw = *reinterpret_cast<device const uint *>(sbase + at);
                const uint bw = *reinterpret_cast<device const uint *>(bbase + at);
                #pragma unroll
                for (uint gg = 0u; gg < 2u; ++gg) {
                    const uint sbits = (sw >> (16u * gg)) & 0xFFFFu;
                    const uint bbits = (bw >> (16u * gg)) & 0xFFFFu;
                    side[(sgid * 2u + gg) * 64u + local] = sbits | (bbits << 16);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto bt = tensor<threadgroup uint4b_format, dextents<int, 2>, tensor_inline>(
                mystage, dextents<int, 2>{128, 64});
            #pragma unroll
            for (uint gg = 0u; gg < 2u; ++gg) {
                const uint g = kc * 2u + gg;
                auto a = at.slice<64, 16>(int(g * 64u), 0);
                auto b = bt.slice<64, 64>(int(gg * 64u), 0);
                op.run(a, b, acc);
                float sx[2];
                #pragma unroll
                for (uint ri = 0u; ri < 2u; ++ri) {
                    const uint row = row_base + 8u * ri;
                    sx[ri] = sums[ulong(dst_row + row) * groups + g];
                }
                #pragma unroll
                for (uint ci = 0u; ci < 8u; ++ci) {
                    const uint2 sb2 = *reinterpret_cast<threadgroup const uint2 *>(
                        &side[(sgid * 2u + gg) * 64u + col_base + 8u * ci]);
                    const uint sbs[2] = {sb2.x, sb2.y};
                    #pragma unroll
                    for (uint j = 0u; j < 2u; ++j) {
                        const float s = bf16_value(ushort(sbs[j] & 0xFFFFu));
                        const float b = bf16_value(ushort(sbs[j] >> 16));
                        #pragma unroll
                        for (uint ri = 0u; ri < 2u; ++ri) {
                            const uint e = ri * 16u + ci * 2u + j;
                            cf[e] = fma(s, acc[e], fma(b, sx[ri], cf[e]));
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint ri = 0u; ri < 2u; ++ri) {
            const uint row = dst_row + row_base + 8u * ri;
            #pragma unroll
            for (uint ci = 0u; ci < 8u; ++ci) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    const uint n = n0 + col_base + 8u * ci + j;
                    const uint e = ri * 16u + ci * 2u + j;
                    y[ulong(row) * rows + n] = cf[e];
                }
            }
        }
    }
}

// Gathers each routed assignment row into its padded half layout and writes the 64-group sums.
// Grid is one warp per assignment; p = [cols, top_k, rows].
kernel void moe_gather_half_sums(device const half *src [[buffer(0)]],
                                 device const uint *slot [[buffer(1)]],
                                 device half *dst [[buffer(2)]],
                                 device float *sums [[buffer(3)]],
                                 constant uint *p [[buffer(4)]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint top_k = p[1];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint index = tgid * 8u + warp;
    if (index >= p[2] * top_k) {
        return;
    }
    const uint row = index / top_k;
    const uint wide = slot[index];
    const uint groups = cols / 64u;
    const uint iters = cols / 256u;
    const ulong sbase = ulong(row) * cols;
    const ulong dbase = ulong(wide) * cols;
    for (uint it = 0u; it < iters; ++it) {
        const uint at = it * 32u + lane;
        const uint4 v = *reinterpret_cast<device const uint4 *>(src + sbase + at * 8u);
        *reinterpret_cast<device uint4 *>(dst + dbase + at * 8u) = v;
        const half2 h0 = as_type<half2>(v.x);
        const half2 h1 = as_type<half2>(v.y);
        const half2 h2 = as_type<half2>(v.z);
        const half2 h3 = as_type<half2>(v.w);
        float sum = 0.0f;
        sum += float(h0.x);
        sum += float(h0.y);
        sum += float(h1.x);
        sum += float(h1.y);
        sum += float(h2.x);
        sum += float(h2.y);
        sum += float(h3.x);
        sum += float(h3.y);
        const uint base_lane = lane & ~7u;
        float total = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            total += simd_shuffle(sum, base_lane + j);
        }
        if ((lane & 7u) == 0u) {
            sums[ulong(wide) * groups + it * 4u + (lane >> 3u)] = total;
        }
    }
}

// 64-group sums over padded half rows, one warp per row; p = [cols, rows].
kernel void half_rows_sums(device const half *x [[buffer(0)]],
                           device float *sums [[buffer(1)]],
                           constant uint *p [[buffer(2)]],
                           uint tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row = tgid * 8u + warp;
    if (row >= p[1]) {
        return;
    }
    const uint groups = cols / 64u;
    const ulong base = ulong(row) * cols;
    if (groups == 8u) {
        // Old 32-lane per-group association, one group at a time.
        for (uint g = 0u; g < 8u; ++g) {
            const uint at = g * 64u + lane * 2u;
            const half2 hv = *reinterpret_cast<device const half2 *>(x + base + at);
            float sum = 0.0f;
            sum += float(hv.x);
            sum += float(hv.y);
            float total = 0.0f;
            for (uint j = 0u; j < 32u; ++j) {
                total += simd_shuffle(sum, j);
            }
            if (lane == 0u) {
                sums[ulong(row) * groups + g] = total;
            }
        }
        return;
    }
    const uint iters = cols / 256u;
    for (uint it = 0u; it < iters; ++it) {
        const uint at = it * 32u + lane;
        const uint4 v = *reinterpret_cast<device const uint4 *>(x + base + at * 8u);
        const half2 h0 = as_type<half2>(v.x);
        const half2 h1 = as_type<half2>(v.y);
        const half2 h2 = as_type<half2>(v.z);
        const half2 h3 = as_type<half2>(v.w);
        float sum = 0.0f;
        sum += float(h0.x);
        sum += float(h0.y);
        sum += float(h1.x);
        sum += float(h1.y);
        sum += float(h2.x);
        sum += float(h2.y);
        sum += float(h3.x);
        sum += float(h3.y);
        const uint base_lane = lane & ~7u;
        float total = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            total += simd_shuffle(sum, base_lane + j);
        }
        if ((lane & 7u) == 0u) {
            sums[ulong(row) * groups + it * 4u + (lane >> 3u)] = total;
        }
    }
}

// Old slow gather kernel for A/B testing.
kernel void moe_gather_half_sums_old(device const half *src [[buffer(0)]],
                                 device const uint *slot [[buffer(1)]],
                                 device half *dst [[buffer(2)]],
                                 device float *sums [[buffer(3)]],
                                 constant uint *p [[buffer(4)]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint top_k = p[1];
    const uint row = tgid / top_k;
    const uint wide = slot[row * top_k + (tgid - row * top_k)];
    const uint groups = cols / 64u;
    const uint tpg = 256u / groups;
    const uint ept = cols / 256u;
    const uint g = tid / tpg;
    const uint lane = tid - g * tpg;
    const uint base = g * 64u + lane * ept;
    const ulong sbase = ulong(row) * cols;
    const ulong dbase = ulong(wide) * cols;
    float sum = 0.0f;
    for (uint i = 0u; i < ept; ++i) {
        const half v = src[sbase + base + i];
        dst[dbase + base + i] = v;
        sum += float(v);
    }
    threadgroup float partial[256];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < groups) {
        float total = 0.0f;
        for (uint i = 0u; i < tpg; ++i) {
            total += partial[tid * tpg + i];
        }
        sums[ulong(wide) * groups + tid] = total;
    }
}

kernel void group_sums_half_rows_old(device const half *x [[buffer(0)]],
                                 device float *sums [[buffer(2)]],
                                 constant uint *p [[buffer(1)]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint groups = cols / 64u;
    const uint tpg = 256u / groups;
    const uint ept = cols / 256u;
    const uint g = tid / tpg;
    const uint lane = tid - g * tpg;
    const uint base = g * 64u + lane * ept;
    const ulong sbase = ulong(tgid) * cols;
    float sum = 0.0f;
    for (uint i = 0u; i < ept; ++i) {
        sum += float(x[sbase + base + i]);
    }
    threadgroup float partial[256];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < groups) {
        float total = 0.0f;
        for (uint i = 0u; i < tpg; ++i) {
            total += partial[tid * tpg + i];
        }
        sums[ulong(tgid) * groups + tid] = total;
    }
}
