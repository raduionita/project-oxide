// Tiled 4-bit affine dense GEMM for verification rows: weights are repacked
// in memory into 64-row plane tiles and decoded by register MMA fragments.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint kTileRows = 64u;
constant constexpr uint kTileColumns = 64u;
constant constexpr uint kRegisterColumns = 16u;
constant constexpr uint kRegisterThreads = 128u;
constant constexpr uint kSpanInputs = 64u;
constant constexpr uint kSpanValues = 512u;
constant constexpr uint kSpanSeeds = 32u;
constant constexpr uint kSpanSums = 16u;
constant constexpr uint kZeroPointOffset = 160u;

// Same 4-bit slot order as the GGUF code pair words.
inline uint dense_quant_slot(uint e) {
    return 8u * ((e >> 2u) & 3u) + 4u * (e >> 4u) + (e & 3u);
}

inline uint dense_xt_offset(uint j, uint kp, uint m) {
    return (((j >> 2u) * 8u + kp) * 4u + (m >> 1u)) * 8u + (j & 3u) * 2u + (m & 1u);
}

inline uint2 dense_klogical(uint k) {
    const uint q = k >> 5u;
    const uint h = (k >> 4u) & 1u;
    const uint a = (k >> 2u) & 3u;
    const uint b = (k >> 1u) & 1u;
    const uint e = k & 1u;
    return uint2(4u * q + 2u * h + b, 2u * a + e);
}

inline uint dense_sums32_offset(uint width) {
    return (width / 16u) * 8u;
}

inline uint dense_sums_per_tile(uint width) {
    return dense_sums32_offset(width) + (width / 32u) * 8u;
}

// Repacks one source 4-bit affine matrix into plane0 and meta tiles.
// p = [rows, padded_rows, cols]
kernel void dense_repack4(device const uint *packed [[buffer(0)]],
                          device const ushort *scales [[buffer(1)]],
                          device const ushort *biases [[buffer(2)]],
                          device uint *plane0 [[buffer(3)]],
                          device uint *meta [[buffer(4)]],
                          constant uint *p [[buffer(5)]],
                          uint gid [[thread_position_in_grid]]) {
    const uint rows = p[0];
    const uint padded = p[1];
    const uint cols = p[2];
    const uint groups = cols >> 5u;
    const uint units = cols >> 6u;
    if (gid >= padded * groups) {
        return;
    }
    const uint row = gid / groups;
    const uint g = gid - row * groups;
    const uint tile = row >> 6u;
    const uint row_in = row & 63u;
    uint result[4] = {0u, 0u, 0u, 0u};
    if (row < rows) {
        const uint words_per_row = cols >> 3u;
        const uint4 w = *reinterpret_cast<device const uint4 *>(
            packed + ulong(row) * words_per_row + g * 4u);
        const uint ws[4] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint x = ws[wi];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint e = wi * 8u + j;
                const uint code = (x >> (4u * j)) & 0xFu;
                const uint slot = dense_quant_slot(e);
                const uint chunk = slot >> 3u;
                const uint within = slot & 7u;
                const uint shift = ((within & 1u) << 4u) | ((within >> 1u) << 2u);
                result[chunk] |= code << shift;
            }
        }
    }
    const uint tile_idx = (tile * groups + g) * kTileRows + row_in;
    reinterpret_cast<device uint4 *>(plane0)[tile_idx] =
        uint4(result[0], result[1], result[2], result[3]);
    if ((g & 1u) == 0u) {
        uint pair = 0u;
        if (row < rows) {
            const uint unit = g >> 1u;
            const uint scale = scales[row * units + unit];
            const uint bias = biases[row * units + unit];
            pair = scale | (bias << 16u);
        }
        meta[(tile * units + (g >> 1u)) * kTileRows + row_in] = pair;
    }
}

// Natural-order 4-bit repack into 64-row expert planes: planes hold the source
// 16-byte group chunks unchanged, meta holds bf16 scale and bias words.
// p = [rows, padded_rows, cols]
kernel void expert_repack4(device const uint4 *packed [[buffer(0)]],
                           device const ushort *scales [[buffer(1)]],
                           device const ushort *biases [[buffer(2)]],
                           device uint4 *plane0 [[buffer(3)]],
                           device uint *meta [[buffer(4)]],
                           constant uint *p [[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
    const uint rows = p[0];
    const uint padded = p[1];
    const uint cols = p[2];
    const uint groups = cols >> 5u;
    const uint units = cols >> 6u;
    if (gid >= padded * groups) {
        return;
    }
    const uint row = gid / groups;
    const uint g = gid - row * groups;
    const uint tile = row >> 6u;
    const uint row_in = row & 63u;
    uint4 v = uint4(0u);
    if (row < rows) {
        const uint4 src = packed[ulong(row) * groups + g];
        // Pair-word layout: each word holds four (even, odd) code pairs in low
        // and high halves so dequant extracts pairs with vector shifts.
        const uint sw[4] = {src.x, src.y, src.z, src.w};
        uint out[4];
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint word = sw[wi];
            uint packed_word = 0u;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint code = (word >> (4u * j)) & 0xFu;
                const uint dst_bit = (j & 1u) != 0u ? 16u + (j >> 1u) * 4u : (j >> 1u) * 4u;
                packed_word |= code << dst_bit;
            }
            out[wi] = packed_word;
        }
        v = uint4(out[0], out[1], out[2], out[3]);
    }
    plane0[(ulong(tile) * groups + g) * 64ul + row_in] = v;
    if ((g & 1u) == 0u) {
        uint word = 0u;
        if (row < rows) {
            const uint u = g >> 1u;
            const uint scale = scales[ulong(row) * units + u];
            const uint bias = biases[ulong(row) * units + u];
            word = scale | (bias << 16u);
        }
        meta[(ulong(tile) * units + (g >> 1u)) * 64ul + row_in] = word;
    }
}

// Repacks one source 8-bit affine matrix into tiled planes with half meta.
// p = [rows, padded_rows, cols]
kernel void dense_repack8(device const uchar *packed [[buffer(0)]],
                          device const ushort *scales [[buffer(1)]],
                          device const ushort *biases [[buffer(2)]],
                          device uint *plane0 [[buffer(3)]],
                          device uint *meta [[buffer(4)]],
                          constant uint *p [[buffer(5)]],
                          uint gid [[thread_position_in_grid]]) {
    const uint rows = p[0];
    const uint padded = p[1];
    const uint cols = p[2];
    const uint groups = cols >> 5u;
    const uint units = cols >> 6u;
    if (gid >= padded * groups) {
        return;
    }
    const uint row = gid / groups;
    const uint g = gid - row * groups;
    const uint tile = row >> 6u;
    const uint row_in = row & 63u;
    const uint tile_idx = (tile * groups + g) * kTileRows + row_in;
    device uchar *dst = reinterpret_cast<device uchar *>(plane0 + tile_idx * 8u);
    if (row >= rows) {
        for (uint i = 0u; i < 32u; ++i) dst[i] = 0;
    } else {
        device const uchar *src = packed + ulong(row) * cols + g * 32ul;
        uchar slots[32];
        for (uint e = 0u; e < 32u; ++e) {
            slots[dense_quant_slot(e)] = src[e];
        }
        for (uint i = 0u; i < 32u; ++i) dst[i] = slots[i];
    }
    if ((g & 1u) == 0u) {
        uint pair = 0u;
        if (row < rows) {
            const uint unit = g >> 1u;
            const uint scale = scales[row * units + unit];
            const uint bias = biases[row * units + unit];
            pair = scale | (bias << 16u);
        }
        meta[(tile * units + (g >> 1u)) * kTileRows + row_in] = pair;
    }
}

// Transposes eight activation rows into the Table16 bf16 fragments and sums.
// p = [width, x_ld, x_off, rows]
kernel void dense_prepare16(device const float *input [[buffer(0)]],
                            device float *table [[buffer(1)]],
                            device float *sums [[buffer(2)]],
                            constant uint *p [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint width = p[0];
    const uint x_ld = p[1];
    const uint x_off = p[2] >> 2u;
    const uint rows = p[3];
    const uint idx = tg.x * 4u + sg;
    const uint span = idx >> 3u;
    const uint row = idx & 7u;
    if (span >= width / kSpanInputs) {
        return;
    }
    const uint k = span * kSpanInputs + 2u * lane;
    float a = 0.0f;
    float b = 0.0f;
    if (row < rows) {
        device const float *xr = input + x_off + ulong(row) * x_ld + k;
        a = xr[0];
        b = xr[1];
    }
    const uint2 l = dense_klogical(2u * lane);
    table[span * kSpanValues + dense_xt_offset(l.x, l.y, row)] = a;
    table[span * kSpanValues + dense_xt_offset(l.x, l.y + 1u, row)] = b;
    float s = float(a) + float(b);
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 4u);
    if ((lane & 7u) == 0u) {
        sums[(span * (kSpanSeeds / 8u) + lane / 8u) * 8u + row] =
            -float(kZeroPointOffset) * s;
    }
    const float s32 = s + simd_shuffle_xor(s, 8u);
    if ((lane & 15u) == 0u) {
        sums[dense_sums32_offset(width) +
             (span * (kSpanSums / 8u) + lane / 16u) * 8u + row] = s32;
    }
}

// Same preparation for both eight-row tables in one dispatch.
// p = [width, x_ld, x_off, rows]
kernel void dense_prepare16_dual(device const float *input [[buffer(0)]],
                                 device float *table [[buffer(1)]],
                                 device float *sums [[buffer(2)]],
                                 constant uint *p [[buffer(3)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint width = p[0];
    const uint x_ld = p[1];
    const uint x_off = p[2] >> 2u;
    const uint rows = p[3];
    const uint idx = tg.x * 4u + sg;
    const uint span = idx >> 3u;
    const uint row = tg.y * 8u + (idx & 7u);
    if (span >= width / kSpanInputs || row >= rows) {
        return;
    }
    const uint k = span * kSpanInputs + 2u * lane;
    device const float *xr = input + x_off + ulong(row) * x_ld + k;
    const float a = xr[0];
    const float b = xr[1];
    const uint2 l = dense_klogical(2u * lane);
    device float *tab = table + ulong(tg.y) * ulong(width) * 8u;
    device float *sum = sums + ulong(tg.y) * ((width / 16u) * 8u + (width / 32u) * 8u);
    tab[span * kSpanValues + dense_xt_offset(l.x, l.y, idx & 7u)] = a;
    tab[span * kSpanValues + dense_xt_offset(l.x, l.y + 1u, idx & 7u)] = b;
    float s = a + b;
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 4u);
    if ((lane & 7u) == 0u) {
        sum[(span * (kSpanSeeds / 8u) + lane / 8u) * 8u + (idx & 7u)] =
            -float(kZeroPointOffset) * s;
    }
    const float s32 = s + simd_shuffle_xor(s, 8u);
    if ((lane & 15u) == 0u) {
        sum[dense_sums32_offset(width) +
            (span * (kSpanSums / 8u) + lane / 16u) * 8u + (idx & 7u)] = s32;
    }
}

struct DenseLane {
    uint fm;
    uint fn;
};

inline DenseLane dense_lane_map(uint lane) {
    const uint qid = lane >> 2u;
    DenseLane l;
    l.fm = (qid & 4u) | ((lane >> 1u) & 3u);
    l.fn = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    return l;
}

template <typename T>
inline thread vec<T, 2> &dense_te(thread simdgroup_matrix<T, 8, 8> &m) {
    return reinterpret_cast<thread vec<T, 2> &>(m.thread_elements());
}

inline void dense_mma(thread float2 &c, half2 a, float2 b) {
    simdgroup_matrix<half, 8, 8> ma;
    simdgroup_matrix<float, 8, 8> mb;
    simdgroup_matrix<float, 8, 8> mc, md;
    dense_te(ma) = a;
    dense_te(mb) = b;
    dense_te(mc) = c;
    simdgroup_multiply_accumulate(md, ma, mb, mc);
    c = dense_te(md);
}

inline uint4 dense_pairs(uint word) {
    return (uint4(word) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
}

inline half2 dense_operand(uint word, uint f) {
    return as_type<half2>(dense_pairs(word)[f] | 0x64006400u) - half2(1024.0h);
}

inline bool dense_split_arrive_last(device atomic_uint *counter, uint splits,
                                    uint tid, threadgroup uint *arrival) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        *arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*arrival != splits - 1u) {
        return false;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return true;
}

inline float2 dense_split_sum(float2 own, uint self, uint splits,
                              device const float *partials, uint stride, uint col,
                              uint row) {
    float2 total = float2(0.0f);
    for (uint s = 0u; s < splits; ++s) {
        float2 other = own;
        if (s != self) {
            device const float *slot =
                partials + (ulong(s) * 8ul + row) * stride + col;
            other = float2(slot[0], slot[stride]);
        }
        total += other;
    }
    return total;
}

// Eight-row dense projection from tiled 4-bit weights.
// p = [input_size, rows, out_stride, splits]
kernel void dense_gemm_r8(device const float *table [[buffer(0)]],
                          device const float *sums [[buffer(1)]],
                          device const uchar *plane0 [[buffer(2)]],
                          device const uint *meta [[buffer(3)]],
                          device float *out [[buffer(4)]],
                          device float *partials [[buffer(5)]],
                          device uint *counters [[buffer(6)]],
                          constant uint *p [[buffer(7)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint K = p[0];
    const uint rows = p[1];
    const uint stride = p[2];
    const uint splits = p[3];
    const uint spans = K / kSpanInputs;
    const uint groups = K / 32u;
    const uint units = spans / 4u;
    const uint u0 = tg.y * units / splits;
    const uint u1 = (tg.y + 1u) * units / splits;
    const DenseLane l = dense_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint c = fn >> 1u;
    const uint base = tg.x * kTileColumns + sg * kRegisterColumns;
    const uint map_lead = p[4];
    const uint map_tail = p[5];
    const uint plane_tile = tg.x < map_lead ? tg.x : (map_tail + tg.x - map_lead);
    const uint plane_row = base % kTileRows;
    threadgroup float2 coefs[256];
    threadgroup float4 tiled[512];
    threadgroup uint arrival;
    float2 *cu = coefs + sg * 64u;
    const uint first = u0 * 4u;
    device const uchar *p0[2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const ulong at = (ulong(plane_tile) * groups + 2ul * first) * kTileRows +
                         plane_row + nf * 8u + fm;
        p0[nf] = plane0 + at * 16ul;
    }
    uint cur[2][2];
    uint nxt[2][2];
    const auto load = [&](thread uint (&ch)[2][2]) {
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            ch[nf][0] = *reinterpret_cast<device const uint *>(p0[nf] + 4u * c);
            ch[nf][1] = *reinterpret_cast<device const uint *>(
                p0[nf] + kTileRows * 16u + 4u * c);
        }
    };
    const device float4 *table4 = reinterpret_cast<const device float4 *>(
        table + ulong(first) * kSpanValues);
    const device float *s32 = sums + dense_sums32_offset(K) +
                              ulong(first) * kSpanSums;
    float2 acc[2] = {float2(0.0f), float2(0.0f)};
    load(cur);
    for (uint u = u0; u < u1; ++u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong span_base = ulong(u - u0) * 4ul * 128ul;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint at = tid + j * 128u;
            tiled[at] = table4[span_base + at];
        }
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint e = lane + 32u * i;
            if (e < 64u) {
                const uint col_local = e & 15u;
                const uint j = e >> 4u;
                const uint column = plane_row + col_local;
                const uint mt = meta[(ulong(plane_tile) * (K / 64u) + (u * 4u + j)) *
                                         kTileRows + column];
                const float s = float(as_type<bfloat>(ushort(mt & 0xFFFFu)));
                const float b = float(as_type<bfloat>(ushort(mt >> 16u)));
                cu[e] = float2(s, b);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint us = 0u; us < 4u; ++us) {
            const bool more = us + 1u < 4u || u + 1u < u1;
            #pragma unroll
            for (uint nf = 0u; nf < 2u; ++nf) {
                p0[nf] += 2u * kTileRows * 16u;
            }
            if (more) {
                load(nxt);
            }
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                half2 a[2][4];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        a[nf][f] = dense_operand(cur[nf][q], f);
                    }
                }
                float2 cs[2];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cs[nf] = cu[us * 16u + nf * 8u + fm];
                }
                const bool closes = q == 1u;
                float2 sum = float2(0.0f);
                if (closes) {
                    sum = *reinterpret_cast<device const float2 *>(s32 + 8u + fn);
                    sum += *reinterpret_cast<device const float2 *>(s32 + fn);
                }
                const uint ti = (8u * q + fm) * 4u + c;
                const float4 tab_a = tiled[(us * 64u + ti) * 2u];
                const float4 tab_b = tiled[(us * 64u + ti) * 2u + 1u];
                const float2 bq[4] = {
                    float2(tab_a.x, tab_a.y), float2(tab_a.z, tab_a.w),
                    float2(tab_b.x, tab_b.y), float2(tab_b.z, tab_b.w),
                };
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    float2 dot = float2(0.0f);
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        dense_mma(dot, a[nf][f], bq[f]);
                    }
                    acc[nf] = fma(dot, cs[nf].x, acc[nf]);
                    if (closes) {
                        acc[nf] = fma(sum, cs[nf].y, acc[nf]);
                    }
                }
            }
            s32 += kSpanSums;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cur[nf][0] = nxt[nf][0];
                    cur[nf][1] = nxt[nf][1];
                }
            }
        }
    }
    if (splits > 1u) {
        device atomic_uint *counter = reinterpret_cast<device atomic_uint *>(counters + tg.x);
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            device float *slot =
                partials + (ulong(tg.y) * 8ul + fn) * stride + col;
            slot[0] = acc[nf].x;
            slot[stride] = acc[nf].y;
        }
        if (!dense_split_arrive_last(counter, splits, tid, &arrival)) {
            return;
        }
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            acc[nf] = dense_split_sum(acc[nf], tg.y, splits, partials, stride, col, fn);
        }
        if (tid == 0u) {
            atomic_store_explicit(counter, 0u, memory_order_relaxed);
        }
    }
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint col = base + nf * 8u + fm;
        if (col < stride) {
            if (fn < rows) {
                out[ulong(fn) * stride + col] = acc[nf].x;
            }
            if (fn + 1u < rows) {
                out[ulong(fn + 1u) * stride + col] = acc[nf].y;
            }
        }
    }
}



inline float2 dense_split_sum16(float2 own, uint self, uint splits,
                               device const float *partials, uint stride,
                               uint col, uint row) {
    float2 total = float2(0.0f);
    for (uint s = 0u; s < splits; ++s) {
        float2 other = own;
        if (s != self) {
            device const float *slot =
                partials + (ulong(s) * 16ul + ulong(row)) * ulong(stride) + ulong(col);
            other = float2(slot[0], slot[stride]);
        }
        total += other;
    }
    return total;
}

kernel void dense_gemm_r16(device const float *table [[buffer(0)]],
                           device const float *sums [[buffer(1)]],
                           device const uchar *plane0 [[buffer(2)]],
                           device const uint *meta [[buffer(3)]],
                           device float *out [[buffer(4)]],
                           device float *partials [[buffer(5)]],
                           device uint *counters [[buffer(6)]],
                           constant uint *p [[buffer(7)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint K = p[0];
    const uint rows = p[1];
    const uint stride = p[2];
    const uint splits = p[3];
    const uint row_half = tg.z;
    const uint spans = K / kSpanInputs;
    const uint groups = K / 32u;
    const uint units = spans / 4u;
    const uint u0 = tg.y * units / splits;
    const uint u1 = (tg.y + 1u) * units / splits;
    DenseLane l = dense_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint c = fn >> 1u;
    const uint base = tg.x * kTileColumns + sg * kRegisterColumns;
    const uint map_lead = p[4];
    const uint map_tail = p[5];
    const uint plane_tile = tg.x < map_lead ? tg.x : (map_tail + tg.x - map_lead);
    const uint plane_row = base % kTileRows;
    threadgroup float2 coefs[256];
    threadgroup float4 tiled[512];
    threadgroup uint arrival;
    float2 *cu = coefs + sg * 64u;
    const uint first = u0 * 4u;
    device const uchar *p0[2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint at = (plane_tile * groups + 2u * first) * 64u + plane_row + nf * 8u + fm;
        p0[nf] = plane0 + ulong(at) * 16ul;
    }
    uint cur[2][2];
    uint nxt[2][2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        cur[nf][0] = *reinterpret_cast<device const uint *>(p0[nf] + 4u * c);
        cur[nf][1] = *reinterpret_cast<device const uint *>(p0[nf] + 64u * 16u + 4u * c);
    }
    device const float4 *table4 = reinterpret_cast<device const float4 *>(table + ulong(first) * kSpanValues);
    device const float4 *table4_b = reinterpret_cast<device const float4 *>(table + ulong(K) * 8ul + ulong(first) * kSpanValues);
    device const float *s32 = sums + dense_sums32_offset(K) + ulong(first) * kSpanSums;
    device const float *s32_b = sums + dense_sums_per_tile(K) + dense_sums32_offset(K) + ulong(first) * kSpanSums;
    float2 acc[2] = {float2(0.0f), float2(0.0f)};
    for (uint u = u0; u < u1; ++u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong span_base = ulong(u - u0) * 4ul * 128ul;
        if (row_half == 0u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint at = tid + j * 128u;
                tiled[at] = table4[span_base + at];
            }
        }
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint e = lane + 32u * i;
            if (e < 64u) {
                const uint col_local = e & 15u;
                const uint j = e >> 4u;
                const uint column = plane_row + col_local;
                const uint mt = meta[(plane_tile * (K / 64u) + (u * 4u + j)) * 64u + column];
                const float s = as_type<float>(uint(mt & 0xFFFFu) << 16u);
                const float b = as_type<float>(uint(mt >> 16u) << 16u);
                cu[e] = float2(s, b);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint us = 0u; us < 4u; ++us) {
            const bool more = us + 1u < 4u || u + 1u < u1;
            #pragma unroll
            for (uint nf = 0u; nf < 2u; ++nf) p0[nf] += 2u * 64u * 16u;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    nxt[nf][0] = *reinterpret_cast<device const uint *>(p0[nf] + 4u * c);
                    nxt[nf][1] = *reinterpret_cast<device const uint *>(p0[nf] + 64u * 16u + 4u * c);
                }
            }
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                half2 a[2][4];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf)
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f)
                        a[nf][f] = dense_operand(cur[nf][q], f);
                float2 cs[2];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) cs[nf] = cu[us * 16u + nf * 8u + fm];
                const bool closes = q == 1u;
                float2 sum = float2(0.0f);
                if (closes) {
                    const device float *sp = row_half == 0u ? s32 : s32_b;
                    sum = *reinterpret_cast<const device float2 *>(sp + 8u + fn) + *reinterpret_cast<const device float2 *>(sp + fn);
                }
                const uint ti = (8u * q + fm) * 4u + c;
                float4 ta;
                float4 tb;
                if (row_half == 0u) {
                    ta = tiled[(us * 64u + ti) * 2u];
                    tb = tiled[(us * 64u + ti) * 2u + 1u];
                } else {
                    const uint base_b = (u - u0) * 4u * 128u + (us * 64u + ti) * 2u;
                    ta = table4_b[base_b];
                    tb = table4_b[base_b + 1u];
                }
                const float2 bq[4] = {float2(ta.x, ta.y), float2(ta.z, ta.w), float2(tb.x, tb.y), float2(tb.z, tb.w)};
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    float2 dot = float2(0.0f);
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        dense_mma(dot, a[nf][f], bq[f]);
                    }
                    acc[nf] = fma(dot, cs[nf].x, acc[nf]);
                    if (closes) {
                        acc[nf] = fma(sum, cs[nf].y, acc[nf]);
                    }
                }
            }
            s32 += kSpanSums;
            s32_b += kSpanSums;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cur[nf][0] = nxt[nf][0];
                    cur[nf][1] = nxt[nf][1];
                }
            }
        }
    }
    const uint row0 = fn + row_half * 8u;
    if (splits > 1u) {
        device atomic_uint *counter = reinterpret_cast<device atomic_uint *>(counters + tg.x * 2u + row_half);
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            if (col < stride) {
                float *slot = partials + (ulong(tg.y) * 16ul + ulong(row0)) * ulong(stride) + ulong(col);
                slot[0] = acc[nf].x;
                slot[stride] = acc[nf].y;
            }
        }
        if (!dense_split_arrive_last(counter, splits, tid, &arrival)) return;
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            if (col < stride) {
                acc[nf] = dense_split_sum16(acc[nf], tg.y, splits, partials, stride, col, row0);
            }
        }
        if (tid == 0u) atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint col = base + nf * 8u + fm;
        if (col < stride) {
            if (row0 < rows) out[ulong(row0) * ulong(stride) + ulong(col)] = acc[nf].x;
            if (row0 + 1u < rows) out[ulong(row0 + 1u) * ulong(stride) + ulong(col)] = acc[nf].y;
        }
    }
}


kernel void dense_gemm_r16_both(device const float *table [[buffer(0)]],
                           device const float *sums [[buffer(1)]],
                           device const uchar *plane0 [[buffer(2)]],
                           device const uint *meta [[buffer(3)]],
                           device float *out [[buffer(4)]],
                           device float *partials [[buffer(5)]],
                           device uint *counters [[buffer(6)]],
                           constant uint *p [[buffer(7)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint K = p[0];
    const uint rows = p[1];
    const uint stride = p[2];
    const uint splits = p[3];
    const uint spans = K / kSpanInputs;
    const uint groups = K / 32u;
    const uint units = spans / 4u;
    const uint u0 = tg.y * units / splits;
    const uint u1 = (tg.y + 1u) * units / splits;
    DenseLane l = dense_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint c = fn >> 1u;
    const uint base = tg.x * kTileColumns + sg * kRegisterColumns;
    const uint map_lead = p[4];
    const uint map_tail = p[5];
    const uint plane_tile = tg.x < map_lead ? tg.x : (map_tail + tg.x - map_lead);
    const uint plane_row = base % kTileRows;
    threadgroup float2 coefs[256];
    threadgroup float4 tiled[512];
    threadgroup uint arrival;
    float2 *cu = coefs + sg * 64u;
    const uint first = u0 * 4u;
    device const uchar *p0[2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint at = (plane_tile * groups + 2u * first) * 64u + plane_row + nf * 8u + fm;
        p0[nf] = plane0 + ulong(at) * 16ul;
    }
    uint cur[2][2];
    uint nxt[2][2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        cur[nf][0] = *reinterpret_cast<device const uint *>(p0[nf] + 4u * c);
        cur[nf][1] = *reinterpret_cast<device const uint *>(p0[nf] + 64u * 16u + 4u * c);
    }
    device const float4 *table4 = reinterpret_cast<device const float4 *>(table + ulong(first) * kSpanValues);
    device const float4 *table4_b = reinterpret_cast<device const float4 *>(table + ulong(K) * 8ul + ulong(first) * kSpanValues);
    device const float *s32 = sums + dense_sums32_offset(K) + ulong(first) * kSpanSums;
    device const float *s32_b = sums + dense_sums_per_tile(K) + dense_sums32_offset(K) + ulong(first) * kSpanSums;
    float2 acc[2] = {float2(0.0f), float2(0.0f)};
    float2 acc_b[2] = {float2(0.0f), float2(0.0f)};
    for (uint u = u0; u < u1; ++u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong span_base = ulong(u - u0) * 4ul * 128ul;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint at = tid + j * 128u;
            tiled[at] = table4[span_base + at];
            }
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint e = lane + 32u * i;
            if (e < 64u) {
                const uint col_local = e & 15u;
                const uint j = e >> 4u;
                const uint column = plane_row + col_local;
                const uint mt = meta[(plane_tile * (K / 64u) + (u * 4u + j)) * 64u + column];
                const float s = as_type<float>(uint(mt & 0xFFFFu) << 16u);
                const float b = as_type<float>(uint(mt >> 16u) << 16u);
                cu[e] = float2(s, b);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint us = 0u; us < 4u; ++us) {
            const bool more = us + 1u < 4u || u + 1u < u1;
            #pragma unroll
            for (uint nf = 0u; nf < 2u; ++nf) p0[nf] += 2u * 64u * 16u;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    nxt[nf][0] = *reinterpret_cast<device const uint *>(p0[nf] + 4u * c);
                    nxt[nf][1] = *reinterpret_cast<device const uint *>(p0[nf] + 64u * 16u + 4u * c);
                }
            }
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                half2 a[2][4];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf)
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f)
                        a[nf][f] = dense_operand(cur[nf][q], f);
                float2 cs[2];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) cs[nf] = cu[us * 16u + nf * 8u + fm];
                const bool closes = q == 1u;
                float2 sum = float2(0.0f);
                float2 sum_b = float2(0.0f);
                if (closes) {
                    sum = *reinterpret_cast<const device float2 *>(s32 + 8u + fn) + *reinterpret_cast<const device float2 *>(s32 + fn);
                    sum_b = *reinterpret_cast<const device float2 *>(s32_b + 8u + fn) + *reinterpret_cast<const device float2 *>(s32_b + fn);
                }
                const uint ti = (8u * q + fm) * 4u + c;
                const float4 ta = tiled[(us * 64u + ti) * 2u];
                const float4 tb = tiled[(us * 64u + ti) * 2u + 1u];
                const uint base_b = (u - u0) * 4u * 128u + (us * 64u + ti) * 2u;
                const float4 ta_b = table4_b[base_b];
                const float4 tb_b = table4_b[base_b + 1u];
                const float2 bq[4] = {float2(ta.x, ta.y), float2(ta.z, ta.w), float2(tb.x, tb.y), float2(tb.z, tb.w)};
                const float2 bq_b[4] = {float2(ta_b.x, ta_b.y), float2(ta_b.z, ta_b.w), float2(tb_b.x, tb_b.y), float2(tb_b.z, tb_b.w)};
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    float2 dot = float2(0.0f);
                    float2 dot_b = float2(0.0f);
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        dense_mma(dot, a[nf][f], bq[f]);
                        dense_mma(dot_b, a[nf][f], bq_b[f]);
                    }
                    acc[nf] = fma(dot, cs[nf].x, acc[nf]);
                    acc_b[nf] = fma(dot_b, cs[nf].x, acc_b[nf]);
                    if (closes) {
                        acc[nf] = fma(sum, cs[nf].y, acc[nf]);
                        acc_b[nf] = fma(sum_b, cs[nf].y, acc_b[nf]);
                    }
                }
            }
            s32 += kSpanSums;
            s32_b += kSpanSums;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cur[nf][0] = nxt[nf][0];
                    cur[nf][1] = nxt[nf][1];
                }
            }
        }
    }
    if (splits > 1u) {
        device atomic_uint *counter = reinterpret_cast<device atomic_uint *>(counters + tg.x);
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            if (col < stride) {
                float *slot = partials + (ulong(tg.y) * 16ul + ulong(fn)) * ulong(stride) + ulong(col);
                slot[0] = acc[nf].x;
                slot[stride] = acc[nf].y;
                slot[8ul * stride] = acc_b[nf].x;
                slot[9ul * stride] = acc_b[nf].y;
            }
        }
        if (!dense_split_arrive_last(counter, splits, tid, &arrival)) return;
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            if (col < stride) {
                acc[nf] = dense_split_sum16(acc[nf], tg.y, splits, partials, stride, col, fn);
                acc_b[nf] = dense_split_sum16(acc_b[nf], tg.y, splits, partials, stride, col, fn + 8u);
            }
        }
        if (tid == 0u) atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint col = base + nf * 8u + fm;
        if (col < stride) {
            if (fn < rows) out[ulong(fn) * ulong(stride) + ulong(col)] = acc[nf].x;
            if (fn + 1u < rows) out[ulong(fn + 1u) * ulong(stride) + ulong(col)] = acc[nf].y;
            if (fn + 8u < rows) out[ulong(fn + 8u) * ulong(stride) + ulong(col)] = acc_b[nf].x;
            if (fn + 9u < rows) out[ulong(fn + 9u) * ulong(stride) + ulong(col)] = acc_b[nf].y;
        }
    }
}



// Fused multi-projection 16-row dense GEMM sharing one prepared input table.
// p = [K, rows, splits, tiles0..3, strides0..3, partial_offsets0..3]
kernel void dense_gemm_r16_fused(device const float *table [[buffer(0)]],
                                 device const float *sums [[buffer(1)]],
                                 device float *partials [[buffer(2)]],
                                 device uint *counters [[buffer(3)]],
                                 constant uint *p [[buffer(4)]],
                                 device const uchar *plane_a [[buffer(5)]],
                                 device const uint *meta_a [[buffer(6)]],
                                 device float *out_a [[buffer(7)]],
                                 device const uchar *plane_b [[buffer(8)]],
                                 device const uint *meta_b [[buffer(9)]],
                                 device float *out_b [[buffer(10)]],
                                 device const uchar *plane_c [[buffer(11)]],
                                 device const uint *meta_c [[buffer(12)]],
                                 device float *out_c [[buffer(13)]],
                                 device const uchar *plane_d [[buffer(14)]],
                                 device const uint *meta_d [[buffer(15)]],
                                 device float *out_d [[buffer(16)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint local = tg.x;
    uint seg = 0u;
    if (local >= p[3]) {
        local -= p[3];
        seg = 1u;
        if (local >= p[4]) {
            local -= p[4];
            seg = 2u;
            if (local >= p[5]) {
                local -= p[5];
                seg = 3u;
            }
        }
    }
    device const uchar *plane0 = seg == 0u ? plane_a : seg == 1u ? plane_b : seg == 2u ? plane_c : plane_d;
    device const uint *meta = seg == 0u ? meta_a : seg == 1u ? meta_b : seg == 2u ? meta_c : meta_d;
    device float *out = seg == 0u ? out_a : seg == 1u ? out_b : seg == 2u ? out_c : out_d;
    const uint stride = p[7u + seg];
    const uint poff = p[11u + seg];
    device float *partial = partials + poff;
    const uint K = p[0];
    const uint rows = p[1];
    const uint splits = p[2];
    const uint spans = K / kSpanInputs;
    const uint groups = K / 32u;
    const uint units = spans / 4u;
    const uint u0 = tg.y * units / splits;
    const uint u1 = (tg.y + 1u) * units / splits;
    DenseLane l = dense_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint c = fn >> 1u;
    const uint base = local * kTileColumns + sg * kRegisterColumns;
    const uint plane_tile = local;
    const uint plane_row = base % kTileRows;
    threadgroup float2 coefs[256];
    threadgroup float4 tiled[512];
    threadgroup uint arrival;
    float2 *cu = coefs + sg * 64u;
    const uint first = u0 * 4u;
    device const uchar *p0[2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint at = (plane_tile * groups + 2u * first) * 64u + plane_row + nf * 8u + fm;
        p0[nf] = plane0 + ulong(at) * 16ul;
    }
    uint cur[2][2];
    uint nxt[2][2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        cur[nf][0] = *reinterpret_cast<device const uint *>(p0[nf] + 4u * c);
        cur[nf][1] = *reinterpret_cast<device const uint *>(p0[nf] + 64u * 16u + 4u * c);
    }
    device const float4 *table4 = reinterpret_cast<device const float4 *>(table + ulong(first) * kSpanValues);
    device const float4 *table4_b = reinterpret_cast<device const float4 *>(table + ulong(K) * 8ul + ulong(first) * kSpanValues);
    device const float *s32 = sums + dense_sums32_offset(K) + ulong(first) * kSpanSums;
    device const float *s32_b = sums + dense_sums_per_tile(K) + dense_sums32_offset(K) + ulong(first) * kSpanSums;
    float2 acc[2] = {float2(0.0f), float2(0.0f)};
    float2 acc_b[2] = {float2(0.0f), float2(0.0f)};
    for (uint u = u0; u < u1; ++u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong span_base = ulong(u - u0) * 4ul * 128ul;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint at = tid + j * 128u;
            tiled[at] = table4[span_base + at];
        }
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint e = lane + 32u * i;
            if (e < 64u) {
                const uint col_local = e & 15u;
                const uint j = e >> 4u;
                const uint column = plane_row + col_local;
                const uint mt = meta[(plane_tile * (K / 64u) + (u * 4u + j)) * 64u + column];
                const float s = as_type<float>(uint(mt & 0xFFFFu) << 16u);
                const float b = as_type<float>(uint(mt >> 16u) << 16u);
                cu[e] = float2(s, b);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint us = 0u; us < 4u; ++us) {
            const bool more = us + 1u < 4u || u + 1u < u1;
            #pragma unroll
            for (uint nf = 0u; nf < 2u; ++nf) p0[nf] += 2u * 64u * 16u;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    nxt[nf][0] = *reinterpret_cast<device const uint *>(p0[nf] + 4u * c);
                    nxt[nf][1] = *reinterpret_cast<device const uint *>(p0[nf] + 64u * 16u + 4u * c);
                }
            }
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                half2 a[2][4];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf)
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f)
                        a[nf][f] = dense_operand(cur[nf][q], f);
                float2 cs[2];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) cs[nf] = cu[us * 16u + nf * 8u + fm];
                const bool closes = q == 1u;
                float2 sum = float2(0.0f);
                float2 sum_b = float2(0.0f);
                if (closes) {
                    sum = *reinterpret_cast<const device float2 *>(s32 + 8u + fn) + *reinterpret_cast<const device float2 *>(s32 + fn);
                    sum_b = *reinterpret_cast<const device float2 *>(s32_b + 8u + fn) + *reinterpret_cast<const device float2 *>(s32_b + fn);
                }
                const uint ti = (8u * q + fm) * 4u + c;
                const float4 ta = tiled[(us * 64u + ti) * 2u];
                const float4 tb = tiled[(us * 64u + ti) * 2u + 1u];
                const uint base_b = (u - u0) * 4u * 128u + (us * 64u + ti) * 2u;
                const float4 ta_b = table4_b[base_b];
                const float4 tb_b = table4_b[base_b + 1u];
                const float2 bq[4] = {float2(ta.x, ta.y), float2(ta.z, ta.w), float2(tb.x, tb.y), float2(tb.z, tb.w)};
                const float2 bq_b[4] = {float2(ta_b.x, ta_b.y), float2(ta_b.z, ta_b.w), float2(tb_b.x, tb_b.y), float2(tb_b.z, tb_b.w)};
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    float2 dot = float2(0.0f);
                    float2 dot_b = float2(0.0f);
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        dense_mma(dot, a[nf][f], bq[f]);
                        dense_mma(dot_b, a[nf][f], bq_b[f]);
                    }
                    acc[nf] = fma(dot, cs[nf].x, acc[nf]);
                    acc_b[nf] = fma(dot_b, cs[nf].x, acc_b[nf]);
                    if (closes) {
                        acc[nf] = fma(sum, cs[nf].y, acc[nf]);
                        acc_b[nf] = fma(sum_b, cs[nf].y, acc_b[nf]);
                    }
                }
            }
            s32 += kSpanSums;
            s32_b += kSpanSums;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cur[nf][0] = nxt[nf][0];
                    cur[nf][1] = nxt[nf][1];
                }
            }
        }
    }
    if (splits > 1u) {
        device atomic_uint *counter = reinterpret_cast<device atomic_uint *>(counters + tg.x);
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            if (col < stride) {
                float *slot = partial + (ulong(tg.y) * 16ul + ulong(fn)) * ulong(stride) + ulong(col);
                slot[0] = acc[nf].x;
                slot[stride] = acc[nf].y;
                slot[8ul * stride] = acc_b[nf].x;
                slot[9ul * stride] = acc_b[nf].y;
            }
        }
        if (!dense_split_arrive_last(counter, splits, tid, &arrival)) return;
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            if (col < stride) {
                acc[nf] = dense_split_sum16(acc[nf], tg.y, splits, partial, stride, col, fn);
                acc_b[nf] = dense_split_sum16(acc_b[nf], tg.y, splits, partial, stride, col, fn + 8u);
            }
        }
        if (tid == 0u) atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint col = base + nf * 8u + fm;
        if (col < stride) {
            if (fn < rows) out[ulong(fn) * ulong(stride) + ulong(col)] = acc[nf].x;
            if (fn + 1u < rows) out[ulong(fn + 1u) * ulong(stride) + ulong(col)] = acc[nf].y;
            if (fn + 8u < rows) out[ulong(fn + 8u) * ulong(stride) + ulong(col)] = acc_b[nf].x;
            if (fn + 9u < rows) out[ulong(fn + 9u) * ulong(stride) + ulong(col)] = acc_b[nf].y;
        }
    }
}

kernel void dense_gemm_r16_fused_split(device const float *table [[buffer(0)]],
                                 device const float *sums [[buffer(1)]],
                                 device float *partials [[buffer(2)]],
                                 device uint *counters [[buffer(3)]],
                                 constant uint *p [[buffer(4)]],
                                 device const uchar *plane_a [[buffer(5)]],
                                 device const uint *meta_a [[buffer(6)]],
                                 device float *out_a [[buffer(7)]],
                                 device const uchar *plane_b [[buffer(8)]],
                                 device const uint *meta_b [[buffer(9)]],
                                 device float *out_b [[buffer(10)]],
                                 device const uchar *plane_c [[buffer(11)]],
                                 device const uint *meta_c [[buffer(12)]],
                                 device float *out_c [[buffer(13)]],
                                 device const uchar *plane_d [[buffer(14)]],
                                 device const uint *meta_d [[buffer(15)]],
                                 device float *out_d [[buffer(16)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint local = tg.x;
    uint seg = 0u;
    if (local >= p[3]) {
        local -= p[3];
        seg = 1u;
        if (local >= p[4]) {
            local -= p[4];
            seg = 2u;
            if (local >= p[5]) {
                local -= p[5];
                seg = 3u;
            }
        }
    }
    device const uchar *plane0 = seg == 0u ? plane_a : seg == 1u ? plane_b : seg == 2u ? plane_c : plane_d;
    device const uint *meta = seg == 0u ? meta_a : seg == 1u ? meta_b : seg == 2u ? meta_c : meta_d;
    device float *out = seg == 0u ? out_a : seg == 1u ? out_b : seg == 2u ? out_c : out_d;
    const uint stride = p[7u + seg];
    const uint poff = p[11u + seg];
    device float *partial = partials + poff;
    const uint K = p[0];
    const uint rows = p[1];
    const uint splits = p[2];
    const uint row_half = tg.z;
    const uint spans = K / kSpanInputs;
    const uint groups = K / 32u;
    const uint units = spans / 4u;
    const uint u0 = tg.y * units / splits;
    const uint u1 = (tg.y + 1u) * units / splits;
    DenseLane l = dense_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint c = fn >> 1u;
    const uint base = local * kTileColumns + sg * kRegisterColumns;
    const uint plane_tile = local;
    const uint plane_row = base % kTileRows;
    threadgroup float2 coefs[256];
    threadgroup float4 tiled[512];
    threadgroup uint arrival;
    float2 *cu = coefs + sg * 64u;
    const uint first = u0 * 4u;
    device const uchar *p0[2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint at = (plane_tile * groups + 2u * first) * 64u + plane_row + nf * 8u + fm;
        p0[nf] = plane0 + ulong(at) * 16ul;
    }
    uint cur[2][2];
    uint nxt[2][2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        cur[nf][0] = *reinterpret_cast<device const uint *>(p0[nf] + 4u * c);
        cur[nf][1] = *reinterpret_cast<device const uint *>(p0[nf] + 64u * 16u + 4u * c);
    }
    device const float4 *table4 = reinterpret_cast<device const float4 *>(table + ulong(first) * kSpanValues);
    device const float4 *table4_b = reinterpret_cast<device const float4 *>(table + ulong(K) * 8ul + ulong(first) * kSpanValues);
    device const float *s32 = sums + dense_sums32_offset(K) + ulong(first) * kSpanSums;
    device const float *s32_b = sums + dense_sums_per_tile(K) + dense_sums32_offset(K) + ulong(first) * kSpanSums;
    float2 acc[2] = {float2(0.0f), float2(0.0f)};
    for (uint u = u0; u < u1; ++u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong span_base = ulong(u - u0) * 4ul * 128ul;
        if (row_half == 0u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint at = tid + j * 128u;
                tiled[at] = table4[span_base + at];
            }
        }
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint e = lane + 32u * i;
            if (e < 64u) {
                const uint col_local = e & 15u;
                const uint j = e >> 4u;
                const uint column = plane_row + col_local;
                const uint mt = meta[(plane_tile * (K / 64u) + (u * 4u + j)) * 64u + column];
                const float s = as_type<float>(uint(mt & 0xFFFFu) << 16u);
                const float b = as_type<float>(uint(mt >> 16u) << 16u);
                cu[e] = float2(s, b);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint us = 0u; us < 4u; ++us) {
            const bool more = us + 1u < 4u || u + 1u < u1;
            #pragma unroll
            for (uint nf = 0u; nf < 2u; ++nf) p0[nf] += 2u * 64u * 16u;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    nxt[nf][0] = *reinterpret_cast<device const uint *>(p0[nf] + 4u * c);
                    nxt[nf][1] = *reinterpret_cast<device const uint *>(p0[nf] + 64u * 16u + 4u * c);
                }
            }
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                half2 a[2][4];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf)
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f)
                        a[nf][f] = dense_operand(cur[nf][q], f);
                float2 cs[2];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) cs[nf] = cu[us * 16u + nf * 8u + fm];
                const bool closes = q == 1u;
                float2 sum = float2(0.0f);
                if (closes) {
                    const device float *sp = row_half == 0u ? s32 : s32_b;
                    sum = *reinterpret_cast<const device float2 *>(sp + 8u + fn) + *reinterpret_cast<const device float2 *>(sp + fn);
                }
                const uint ti = (8u * q + fm) * 4u + c;
                float4 ta;
                float4 tb;
                if (row_half == 0u) {
                    ta = tiled[(us * 64u + ti) * 2u];
                    tb = tiled[(us * 64u + ti) * 2u + 1u];
                } else {
                    const uint base_b = (u - u0) * 4u * 128u + (us * 64u + ti) * 2u;
                    ta = table4_b[base_b];
                    tb = table4_b[base_b + 1u];
                }
                const float2 bq[4] = {float2(ta.x, ta.y), float2(ta.z, ta.w), float2(tb.x, tb.y), float2(tb.z, tb.w)};
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    float2 dot = float2(0.0f);
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        dense_mma(dot, a[nf][f], bq[f]);
                    }
                    acc[nf] = fma(dot, cs[nf].x, acc[nf]);
                    if (closes) {
                        acc[nf] = fma(sum, cs[nf].y, acc[nf]);
                    }
                }
            }
            s32 += kSpanSums;
            s32_b += kSpanSums;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cur[nf][0] = nxt[nf][0];
                    cur[nf][1] = nxt[nf][1];
                }
            }
        }
    }
    const uint row0 = fn + row_half * 8u;
    if (splits > 1u) {
        device atomic_uint *counter = reinterpret_cast<device atomic_uint *>(counters + tg.x * 2u + row_half);
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            if (col < stride) {
                float *slot = partial + (ulong(tg.y) * 16ul + ulong(row0)) * ulong(stride) + ulong(col);
                slot[0] = acc[nf].x;
                slot[stride] = acc[nf].y;
            }
        }
        if (!dense_split_arrive_last(counter, splits, tid, &arrival)) return;
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            if (col < stride) {
                acc[nf] = dense_split_sum16(acc[nf], tg.y, splits, partial, stride, col, row0);
            }
        }
        if (tid == 0u) atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint col = base + nf * 8u + fm;
        if (col < stride) {
            if (row0 < rows) out[ulong(row0) * ulong(stride) + ulong(col)] = acc[nf].x;
            if (row0 + 1u < rows) out[ulong(row0 + 1u) * ulong(stride) + ulong(col)] = acc[nf].y;
        }
    }
}

inline uint4 dense_byte_pairs8(uint2 q) {
    const uint2 a = uint2((q.x & 0xFFu) | ((q.x & 0xFF00u) << 8u),
                          ((q.x >> 16u) & 0xFFu) | ((q.x >> 8u) & 0xFF0000u));
    const uint2 b = uint2((q.y & 0xFFu) | ((q.y & 0xFF00u) << 8u),
                          ((q.y >> 16u) & 0xFFu) | ((q.y >> 8u) & 0xFF0000u));
    return uint4(a.x, a.y, b.x, b.y);
}

inline half2 dense_operand8(uint2 chunk, uint f) {
    const uint pair = dense_byte_pairs8(chunk)[f];
    return as_type<half2>(pair | 0x64006400u) - half2(1024.0h);
}

// Eight-row dense projection from tiled 8-bit affine weights.
// p = [input_size, rows, out_stride, splits, map_lead, map_tail]
kernel void dense_gemm_r8_q8(device const float *table [[buffer(0)]],
                             device const float *sums [[buffer(1)]],
                             device const uchar *plane0 [[buffer(2)]],
                             device const uint *meta [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             device float *partials [[buffer(5)]],
                             device uint *counters [[buffer(6)]],
                             constant uint *p [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint K = p[0];
    const uint rows = p[1];
    const uint stride = p[2];
    const uint splits = p[3];
    const uint spans = K / kSpanInputs;
    const uint groups = K / 32u;
    const uint units = spans / 4u;
    const uint u0 = tg.y * units / splits;
    const uint u1 = (tg.y + 1u) * units / splits;
    const DenseLane l = dense_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint c = fn >> 1u;
    const uint base = tg.x * kTileColumns + sg * kRegisterColumns;
    const uint map_lead = p[4];
    const uint map_tail = p[5];
    const uint plane_tile = tg.x < map_lead ? tg.x : (map_tail + tg.x - map_lead);
    const uint plane_row = base % kTileRows;
    threadgroup float2 coefs[256];
    threadgroup uint arrival;
    float2 *cu = coefs + sg * 64u;
    const uint first = u0 * 4u;
    device const uchar *p0[2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const ulong at = (ulong(plane_tile) * groups + 2ul * first) * kTileRows +
                         plane_row + nf * 8u + fm;
        p0[nf] = plane0 + at * 32ul;
    }
    uint2 cur[2][2];
    uint2 nxt[2][2];
    const auto load = [&](thread uint2 (&ch)[2][2]) {
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            ch[nf][0] = *reinterpret_cast<device const uint2 *>(p0[nf] + 8u * c);
            ch[nf][1] = *reinterpret_cast<device const uint2 *>(
                p0[nf] + kTileRows * 32u + 8u * c);
        }
    };
    const device vec<float, 8> *xt =
        reinterpret_cast<device const vec<float, 8> *>(table + ulong(first) * kSpanValues);
    const device float *s32 = sums + dense_sums32_offset(K) +
                              ulong(first) * kSpanSums;
    float2 acc[2] = {float2(0.0f), float2(0.0f)};
    load(cur);
    for (uint u = u0; u < u1; ++u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint e = lane + 32u * i;
            if (e < 64u) {
                const uint col_local = e & 15u;
                const uint j = e >> 4u;
                const uint column = plane_row + col_local;
                const uint mt = meta[(ulong(plane_tile) * (K / 64u) + (u * 4u + j)) *
                                         kTileRows + column];
                const float s = float(as_type<half>(ushort(mt & 0xFFFFu)));
                const float b = float(as_type<half>(ushort(mt >> 16u)));
                cu[e] = float2(s, b);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint us = 0u; us < 4u; ++us) {
            const bool more = us + 1u < 4u || u + 1u < u1;
            #pragma unroll
            for (uint nf = 0u; nf < 2u; ++nf) {
                p0[nf] += 2u * kTileRows * 32u;
            }
            if (more) {
                load(nxt);
            }
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                half2 a[2][4];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        a[nf][f] = dense_operand8(cur[nf][q], f);
                    }
                }
                float2 cs[2];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cs[nf] = cu[us * 16u + nf * 8u + fm];
                }
                const bool closes = q == 1u;
                float2 sum = float2(0.0f);
                if (closes) {
                    sum = *reinterpret_cast<device const float2 *>(s32 + 8u + fn);
                    sum += *reinterpret_cast<device const float2 *>(s32 + fn);
                }
                const vec<float, 8> bq = xt[(8u * q + fm) * 4u + c];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    float2 dot = float2(0.0f);
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        const float2 bp =
                            reinterpret_cast<thread const float2 *>(&bq)[f];
                        dense_mma(dot, a[nf][f], bp);
                    }
                    acc[nf] = fma(dot, cs[nf].x, acc[nf]);
                    if (closes) {
                        acc[nf] = fma(sum, cs[nf].y, acc[nf]);
                    }
                }
            }
            xt += kSpanValues / 8u;
            s32 += kSpanSums;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cur[nf][0] = nxt[nf][0];
                    cur[nf][1] = nxt[nf][1];
                }
            }
        }
    }
    if (splits > 1u) {
        device atomic_uint *counter = reinterpret_cast<device atomic_uint *>(counters + tg.x);
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            device float *slot =
                partials + (ulong(tg.y) * 8ul + fn) * stride + col;
            slot[0] = acc[nf].x;
            slot[stride] = acc[nf].y;
        }
        if (!dense_split_arrive_last(counter, splits, tid, &arrival)) {
            return;
        }
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            acc[nf] = dense_split_sum(acc[nf], tg.y, splits, partials, stride, col, fn);
        }
        if (tid == 0u) {
            atomic_store_explicit(counter, 0u, memory_order_relaxed);
        }
    }
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint col = base + nf * 8u + fm;
        if (col < stride) {
            if (fn < rows) {
                out[ulong(fn) * stride + col] = acc[nf].x;
            }
            if (fn + 1u < rows) {
                out[ulong(fn + 1u) * stride + col] = acc[nf].y;
            }
        }
    }
}

// Fused multi-projection dense GEMM sharing one prepared input table.
// p = [K, rows, splits, tiles0..3, strides0..3, partial_offsets0..3]
kernel void dense_gemm_r8_fused(device const float *table [[buffer(0)]],
                                device const float *sums [[buffer(1)]],
                                device float *partials [[buffer(2)]],
                                device uint *counters [[buffer(3)]],
                                constant uint *p [[buffer(4)]],
                                device const uchar *plane_a [[buffer(5)]],
                                device const uint *meta_a [[buffer(6)]],
                                device float *out_a [[buffer(7)]],
                                device const uchar *plane_b [[buffer(8)]],
                                device const uint *meta_b [[buffer(9)]],
                                device float *out_b [[buffer(10)]],
                                device const uchar *plane_c [[buffer(11)]],
                                device const uint *meta_c [[buffer(12)]],
                                device float *out_c [[buffer(13)]],
                                device const uchar *plane_d [[buffer(14)]],
                                device const uint *meta_d [[buffer(15)]],
                                device float *out_d [[buffer(16)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint local = tg.x;
    uint seg = 0u;
    if (local >= p[3]) {
        local -= p[3];
        seg = 1u;
        if (local >= p[4]) {
            local -= p[4];
            seg = 2u;
            if (local >= p[5]) {
                local -= p[5];
                seg = 3u;
            }
        }
    }
    device const uchar *plane0 = seg == 0u ? plane_a : seg == 1u ? plane_b : seg == 2u ? plane_c : plane_d;
    device const uint *meta = seg == 0u ? meta_a : seg == 1u ? meta_b : seg == 2u ? meta_c : meta_d;
    device float *out = seg == 0u ? out_a : seg == 1u ? out_b : seg == 2u ? out_c : out_d;
    const uint stride = p[7u + seg];
    const uint poff = p[11u + seg];
    const uint K = p[0];
    const uint rows = p[1];
    const uint splits = p[2];
    const uint spans = K / kSpanInputs;
    const uint groups = K / 32u;
    const uint units = spans / 4u;
    const uint u0 = tg.y * units / splits;
    const uint u1 = (tg.y + 1u) * units / splits;
    const DenseLane l = dense_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint c = fn >> 1u;
    const uint base = local * kTileColumns + sg * kRegisterColumns;
    const uint plane_tile = local;
    const uint plane_row = base % kTileRows;
    threadgroup float2 coefs[256];
    threadgroup uint arrival;
    float2 *cu = coefs + sg * 64u;
    const uint first = u0 * 4u;
    device const uchar *p0[2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const ulong at = (ulong(plane_tile) * groups + 2ul * first) * kTileRows +
                         plane_row + nf * 8u + fm;
        p0[nf] = plane0 + at * 16ul;
    }
    uint cur[2][2];
    uint nxt[2][2];
    const auto load = [&](thread uint (&ch)[2][2]) {
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            ch[nf][0] = *reinterpret_cast<device const uint *>(p0[nf] + 4u * c);
            ch[nf][1] = *reinterpret_cast<device const uint *>(
                p0[nf] + kTileRows * 16u + 4u * c);
        }
    };
    const device vec<float, 8> *xt =
        reinterpret_cast<device const vec<float, 8> *>(table + ulong(first) * kSpanValues);
    const device float *s32 = sums + dense_sums32_offset(K) + ulong(first) * kSpanSums;
    float2 acc[2] = {float2(0.0f), float2(0.0f)};
    load(cur);
    for (uint u = u0; u < u1; ++u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint e = lane + 32u * i;
            if (e < 64u) {
                const uint col_local = e & 15u;
                const uint j = e >> 4u;
                const uint column = plane_row + col_local;
                const uint mt = meta[(ulong(plane_tile) * (K / 64u) + (u * 4u + j)) *
                                         kTileRows + column];
                const float s = float(as_type<bfloat>(ushort(mt & 0xFFFFu)));
                const float b = float(as_type<bfloat>(ushort(mt >> 16u)));
                cu[e] = float2(s, b);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint us = 0u; us < 4u; ++us) {
            const bool more = us + 1u < 4u || u + 1u < u1;
            #pragma unroll
            for (uint nf = 0u; nf < 2u; ++nf) {
                p0[nf] += 2u * kTileRows * 16u;
            }
            if (more) {
                load(nxt);
            }
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                half2 a[2][4];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        a[nf][f] = dense_operand(cur[nf][q], f);
                    }
                }
                float2 cs[2];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cs[nf] = cu[us * 16u + nf * 8u + fm];
                }
                const bool closes = q == 1u;
                float2 sum = float2(0.0f);
                if (closes) {
                    sum = *reinterpret_cast<device const float2 *>(s32 + 8u + fn);
                    sum += *reinterpret_cast<device const float2 *>(s32 + fn);
                }
                const vec<float, 8> bq = xt[(8u * q + fm) * 4u + c];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    float2 dot = float2(0.0f);
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        const float2 bp =
                            reinterpret_cast<thread const float2 *>(&bq)[f];
                        dense_mma(dot, a[nf][f], bp);
                    }
                    acc[nf] = fma(dot, cs[nf].x, acc[nf]);
                    if (closes) {
                        acc[nf] = fma(sum, cs[nf].y, acc[nf]);
                    }
                }
            }
            xt += kSpanValues / 8u;
            s32 += kSpanSums;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cur[nf][0] = nxt[nf][0];
                    cur[nf][1] = nxt[nf][1];
                }
            }
        }
    }
    if (splits > 1u) {
        device float *part = partials + poff;
        device atomic_uint *counter = reinterpret_cast<device atomic_uint *>(counters + tg.x);
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            device float *slot = part + (ulong(tg.y) * 8ul + fn) * stride + col;
            slot[0] = acc[nf].x;
            slot[stride] = acc[nf].y;
        }
        if (!dense_split_arrive_last(counter, splits, tid, &arrival)) {
            return;
        }
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            acc[nf] = dense_split_sum(acc[nf], tg.y, splits, part, stride, col, fn);
        }
        if (tid == 0u) {
            atomic_store_explicit(counter, 0u, memory_order_relaxed);
        }
    }
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint col = base + nf * 8u + fm;
        if (col < stride) {
            if (fn < rows) {
                out[ulong(fn) * stride + col] = acc[nf].x;
            }
            if (fn + 1u < rows) {
                out[ulong(fn + 1u) * stride + col] = acc[nf].y;
            }
        }
    }
}

// Eight-row dense projection with one 8-column register fragment per
// simdgroup, doubling threadgroups for latency-bound small projections.
// p = [input_size, rows, out_stride, splits, map_lead, map_tail]
kernel void dense_gemm_r8_n8(device const float *table [[buffer(0)]],
                             device const float *sums [[buffer(1)]],
                             device const uchar *plane0 [[buffer(2)]],
                             device const uint *meta [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             device float *partials [[buffer(5)]],
                             device uint *counters [[buffer(6)]],
                             constant uint *p [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint K = p[0];
    const uint rows = p[1];
    const uint stride = p[2];
    const uint splits = p[3];
    const uint spans = K / kSpanInputs;
    const uint groups = K / 32u;
    const uint units = spans / 4u;
    const uint u0 = tg.y * units / splits;
    const uint u1 = (tg.y + 1u) * units / splits;
    const DenseLane l = dense_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint c = fn >> 1u;
    const uint map_lead = p[4];
    const uint map_tail = p[5];
    const uint mapped = tg.x < map_lead ? tg.x : (map_tail + tg.x - map_lead);
    const uint plane_tile = mapped >> 1u;
    const uint plane_row = ((mapped & 1u) * 32u) + sg * 8u;
    const uint base = tg.x * 32u + sg * 8u;
    threadgroup float2 coefs[256];
    threadgroup uint arrival;
    float2 *cu = coefs + sg * 64u;
    const uint first = u0 * 4u;
    const ulong at = (ulong(plane_tile) * groups + 2ul * first) * kTileRows +
                     plane_row + fm;
    device const uchar *p0 = plane0 + at * 16ul;
    uint cur[2];
    uint nxt[2];
    const auto load = [&](thread uint (&ch)[2]) {
        ch[0] = *reinterpret_cast<device const uint *>(p0 + 4u * c);
        ch[1] = *reinterpret_cast<device const uint *>(p0 + kTileRows * 16u + 4u * c);
    };
    const device vec<float, 8> *xt =
        reinterpret_cast<device const vec<float, 8> *>(table + ulong(first) * kSpanValues);
    const device float *s32 = sums + dense_sums32_offset(K) + ulong(first) * kSpanSums;
    float2 acc = float2(0.0f);
    load(cur);
    for (uint u = u0; u < u1; ++u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint e = lane + 32u * i;
            if (e < 64u) {
                const uint col_local = e & 15u;
                const uint j = e >> 4u;
                const uint column = plane_row + col_local;
                const uint mt = meta[(ulong(plane_tile) * (K / 64u) + (u * 4u + j)) *
                                         kTileRows + column];
                const float s = float(as_type<bfloat>(ushort(mt & 0xFFFFu)));
                const float b = float(as_type<bfloat>(ushort(mt >> 16u)));
                cu[e] = float2(s, b);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint us = 0u; us < 4u; ++us) {
            const bool more = us + 1u < 4u || u + 1u < u1;
            p0 += 2u * kTileRows * 16u;
            if (more) load(nxt);
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                half2 a[4];
                #pragma unroll
                for (uint f = 0u; f < 4u; ++f) a[f] = dense_operand(cur[q], f);
                const float2 cs = cu[us * 16u + fm];
                const bool closes = q == 1u;
                float2 sum = float2(0.0f);
                if (closes) {
                    sum = *reinterpret_cast<device const float2 *>(s32 + 8u + fn);
                    sum += *reinterpret_cast<device const float2 *>(s32 + fn);
                }
                const vec<float, 8> bq = xt[(8u * q + fm) * 4u + c];
                float2 dot = float2(0.0f);
                #pragma unroll
                for (uint f = 0u; f < 4u; ++f) {
                    const float2 bp = reinterpret_cast<thread const float2 *>(&bq)[f];
                    dense_mma(dot, a[f], bp);
                }
                acc = fma(dot, cs.x, acc);
                if (closes) acc = fma(sum, cs.y, acc);
            }
            xt += kSpanValues / 8u;
            s32 += kSpanSums;
            if (more) { cur[0] = nxt[0]; cur[1] = nxt[1]; }
        }
    }
    if (splits > 1u) {
        device atomic_uint *counter = reinterpret_cast<device atomic_uint *>(counters + tg.x);
        const uint col = base + fm;
        device float *slot = partials + (ulong(tg.y) * 8ul + fn) * stride + col;
        slot[0] = acc.x;
        slot[stride] = acc.y;
        if (!dense_split_arrive_last(counter, splits, tid, &arrival)) return;
        acc = dense_split_sum(acc, tg.y, splits, partials, stride, col, fn);
        if (tid == 0u) atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }
    const uint col = base + fm;
    if (col < stride) {
        if (fn < rows) out[ulong(fn) * stride + col] = acc.x;
        if (fn + 1u < rows) out[ulong(fn + 1u) * stride + col] = acc.y;
    }
}

// Fused multi-segment eight-row projection from tiled 8-bit weights.
// p = [K, rows, splits, tiles0..3, strides0..3, partial_offsets0..3]
kernel void dense_gemm_r8_q8_fused(device const float *table [[buffer(0)]],
                                   device const float *sums [[buffer(1)]],
                                   device float *partials [[buffer(2)]],
                                   device uint *counters [[buffer(3)]],
                                   constant uint *p [[buffer(4)]],
                                   device const uchar *plane_a [[buffer(5)]],
                                   device const uint *meta_a [[buffer(6)]],
                                   device float *out_a [[buffer(7)]],
                                   device const uchar *plane_b [[buffer(8)]],
                                   device const uint *meta_b [[buffer(9)]],
                                   device float *out_b [[buffer(10)]],
                                   device const uchar *plane_c [[buffer(11)]],
                                   device const uint *meta_c [[buffer(12)]],
                                   device float *out_c [[buffer(13)]],
                                   device const uchar *plane_d [[buffer(14)]],
                                   device const uint *meta_d [[buffer(15)]],
                                   device float *out_d [[buffer(16)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    uint local = tg.x;
    uint seg = 0u;
    if (local >= p[3]) {
        local -= p[3];
        seg = 1u;
        if (local >= p[4]) {
            local -= p[4];
            seg = 2u;
            if (local >= p[5]) {
                local -= p[5];
                seg = 3u;
            }
        }
    }
    device const uchar *plane0 = seg == 0u ? plane_a : seg == 1u ? plane_b : seg == 2u ? plane_c : plane_d;
    device const uint *meta = seg == 0u ? meta_a : seg == 1u ? meta_b : seg == 2u ? meta_c : meta_d;
    device float *out = seg == 0u ? out_a : seg == 1u ? out_b : seg == 2u ? out_c : out_d;
    const uint stride = p[7u + seg];
    const uint poff = p[11u + seg];
    const uint K = p[0];
    const uint rows = p[1];
    const uint splits = p[2];
    const uint spans = K / kSpanInputs;
    const uint groups = K / 32u;
    const uint units = spans / 4u;
    const uint u0 = tg.y * units / splits;
    const uint u1 = (tg.y + 1u) * units / splits;
    const DenseLane l = dense_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint c = fn >> 1u;
    const uint base = local * kTileColumns + sg * kRegisterColumns;
    const uint plane_tile = local;
    const uint plane_row = base % kTileRows;
    threadgroup float2 coefs[256];
    threadgroup uint arrival;
    float2 *cu = coefs + sg * 64u;
    const uint first = u0 * 4u;
    device const uchar *p0[2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const ulong at = (ulong(plane_tile) * groups + 2ul * first) * kTileRows +
                         plane_row + nf * 8u + fm;
        p0[nf] = plane0 + at * 32ul;
    }
    uint2 cur[2][2];
    uint2 nxt[2][2];
    const auto load = [&](thread uint2 (&ch)[2][2]) {
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            ch[nf][0] = *reinterpret_cast<device const uint2 *>(p0[nf] + 8u * c);
            ch[nf][1] = *reinterpret_cast<device const uint2 *>(
                p0[nf] + kTileRows * 32u + 8u * c);
        }
    };
    const device vec<float, 8> *xt =
        reinterpret_cast<device const vec<float, 8> *>(table + ulong(first) * kSpanValues);
    const device float *s32 = sums + dense_sums32_offset(K) + ulong(first) * kSpanSums;
    float2 acc[2] = {float2(0.0f), float2(0.0f)};
    load(cur);
    for (uint u = u0; u < u1; ++u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint e = lane + 32u * i;
            if (e < 64u) {
                const uint col_local = e & 15u;
                const uint j = e >> 4u;
                const uint column = plane_row + col_local;
                const uint mt = meta[(ulong(plane_tile) * (K / 64u) + (u * 4u + j)) *
                                         kTileRows + column];
                const float s = float(as_type<half>(ushort(mt & 0xFFFFu)));
                const float b = float(as_type<half>(ushort(mt >> 16u)));
                cu[e] = float2(s, b);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint us = 0u; us < 4u; ++us) {
            const bool more = us + 1u < 4u || u + 1u < u1;
            #pragma unroll
            for (uint nf = 0u; nf < 2u; ++nf) {
                p0[nf] += 2u * kTileRows * 32u;
            }
            if (more) {
                load(nxt);
            }
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                half2 a[2][4];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        a[nf][f] = dense_operand8(cur[nf][q], f);
                    }
                }
                float2 cs[2];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cs[nf] = cu[us * 16u + nf * 8u + fm];
                }
                const bool closes = q == 1u;
                float2 sum = float2(0.0f);
                if (closes) {
                    sum = *reinterpret_cast<device const float2 *>(s32 + 8u + fn);
                    sum += *reinterpret_cast<device const float2 *>(s32 + fn);
                }
                const vec<float, 8> bq = xt[(8u * q + fm) * 4u + c];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    float2 dot = float2(0.0f);
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        const float2 bp = reinterpret_cast<thread const float2 *>(&bq)[f];
                        dense_mma(dot, a[nf][f], bp);
                    }
                    acc[nf] = fma(dot, cs[nf].x, acc[nf]);
                    if (closes) {
                        acc[nf] = fma(sum, cs[nf].y, acc[nf]);
                    }
                }
            }
            xt += kSpanValues / 8u;
            s32 += kSpanSums;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cur[nf][0] = nxt[nf][0];
                    cur[nf][1] = nxt[nf][1];
                }
            }
        }
    }
    if (splits > 1u) {
        device float *part = partials + poff;
        device atomic_uint *counter = reinterpret_cast<device atomic_uint *>(counters + tg.x);
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            device float *slot = part + (ulong(tg.y) * 8ul + fn) * stride + col;
            slot[0] = acc[nf].x;
            slot[stride] = acc[nf].y;
        }
        if (!dense_split_arrive_last(counter, splits, tid, &arrival)) {
            return;
        }
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            acc[nf] = dense_split_sum(acc[nf], tg.y, splits, part, stride, col, fn);
        }
        if (tid == 0u) {
            atomic_store_explicit(counter, 0u, memory_order_relaxed);
        }
    }
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint col = base + nf * 8u + fm;
        if (col < stride) {
            if (fn < rows) {
                out[ulong(fn) * stride + col] = acc[nf].x;
            }
            if (fn + 1u < rows) {
                out[ulong(fn + 1u) * stride + col] = acc[nf].y;
            }
        }
    }
}

// Hyper mix and activation prepare for the next tiled projection.
// p = [rows, hidden, hc]
kernel void hyper_mix_prepare(device const float *up [[buffer(0)]],
                              device const float *normed [[buffer(1)]],
                              device float *mixed [[buffer(2)]],
                              device half *mixed_half [[buffer(3)]],
                              device float *table [[buffer(4)]],
                              device float *sums [[buffer(5)]],
                              constant uint *p [[buffer(6)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = p[0];
    const uint hidden = p[1];
    const uint hc = p[2];
    const uint idx = tg.x * 4u + sg;
    const uint span = idx >> 3u;
    const uint row_local = idx & 7u;
    const uint row = tg.y * 8u + row_local;
    if (span >= hidden / kSpanInputs) {
        return;
    }
    const uint k = span * kSpanInputs + 2u * lane;
    float a = 0.0f;
    float b = 0.0f;
    if (row < rows) {
        const uint at = row * hc * hidden + k;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        #pragma unroll
        for (uint copy = 0u; copy < hc; ++copy) {
            const uint slot = at + copy * hidden;
            sum0 += (1.0f / (1.0f + exp(-up[slot]))) * normed[slot];
            sum1 += (1.0f / (1.0f + exp(-up[slot + 1u]))) * normed[slot + 1u];
        }
        const float inv = 1.0f / float(hc);
        a = sum0 * inv;
        b = sum1 * inv;
        mixed[row * hidden + k] = a;
        mixed[row * hidden + k + 1u] = b;
        mixed_half[row * hidden + k] = half(a);
        mixed_half[row * hidden + k + 1u] = half(b);
    }
    device float *tab = table + ulong(tg.y) * ulong(hidden) * 8u;
    device float *sum_tile = sums + ulong(tg.y) * ulong(dense_sums_per_tile(hidden));
    const uint2 l = dense_klogical(2u * lane);
    tab[span * kSpanValues + dense_xt_offset(l.x, l.y, row_local)] = a;
    tab[span * kSpanValues + dense_xt_offset(l.x, l.y + 1u, row_local)] = b;
    float s = float(a) + float(b);
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 4u);
    if ((lane & 7u) == 0u) {
        sum_tile[(span * (kSpanSeeds / 8u) + lane / 8u) * 8u + row_local] =
            -float(kZeroPointOffset) * s;
    }
    const float s32 = s + simd_shuffle_xor(s, 8u);
    if ((lane & 15u) == 0u) {
        sum_tile[dense_sums32_offset(hidden) +
             (span * (kSpanSums / 8u) + lane / 16u) * 8u + row_local] = s32;
    }
}

// Hyper post and activation prepare for the up projection.
// p = [rows, down_ld, lowrank, hc, inject_hc]
kernel void hyper_post_prepare(device const float *down [[buffer(0)]],
                               device float *inject [[buffer(1)]],
                               device float *table [[buffer(2)]],
                               device float *sums [[buffer(3)]],
                               constant uint *p [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = p[0];
    const uint ld = p[1];
    const uint lowrank = p[2];
    const uint hc = p[3];
    const uint inject_hc = p[4];
    const uint idx = tg.x * 4u + sg;
    const uint span = idx >> 3u;
    const uint row_local = idx & 7u;
    const uint row = tg.y * 8u + row_local;
    const uint flat = idx * 32u + lane;
    if (tg.y == 0u && flat < rows * hc) {
        const uint r = flat / hc;
        const uint c = flat - r * hc;
        const float raw = down[r * ld + lowrank + c];
        const float value = raw * (1.0f / float(hc));
        inject[r * hc + c] = 2.0f / (1.0f + exp(-value));
    }
    if (span >= lowrank / kSpanInputs) {
        return;
    }
    const uint k = span * kSpanInputs + 2u * lane;
    float a = 0.0f;
    float b = 0.0f;
    if (row < rows) {
        const float va = down[row * ld + k] * (1.0f / float(hc));
        const float vb = down[row * ld + k + 1u] * (1.0f / float(hc));
        a = va / (1.0f + exp(-va));
        b = vb / (1.0f + exp(-vb));
    }
    device float *tab = table + ulong(tg.y) * ulong(lowrank) * 8u;
    device float *sum_tile = sums + ulong(tg.y) * ulong(dense_sums_per_tile(lowrank));
    const uint2 l = dense_klogical(2u * lane);
    tab[span * kSpanValues + dense_xt_offset(l.x, l.y, row_local)] = a;
    tab[span * kSpanValues + dense_xt_offset(l.x, l.y + 1u, row_local)] = b;
    float s = float(a) + float(b);
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 4u);
    if ((lane & 7u) == 0u) {
        sum_tile[(span * (kSpanSeeds / 8u) + lane / 8u) * 8u + row_local] =
            -float(kZeroPointOffset) * s;
    }
    const float s32 = s + simd_shuffle_xor(s, 8u);
    if ((lane & 15u) == 0u) {
        sum_tile[dense_sums32_offset(lowrank) +
             (span * (kSpanSums / 8u) + lane / 16u) * 8u + row_local] = s32;
    }
    const uint unused = inject_hc;
    (void)unused;
}

// SwiGLU and activation prepare for the shared down projection.
// p = [rows, width]
kernel void swiglu_prepare(device const float *gate [[buffer(0)]],
                           device const float *up [[buffer(1)]],
                           device float *table [[buffer(2)]],
                           device float *sums [[buffer(3)]],
                           constant uint *p [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = p[0];
    const uint width = p[1];
    const uint idx = tg.x * 4u + sg;
    const uint span = idx >> 3u;
    const uint row = idx & 7u;
    if (span >= width / kSpanInputs) {
        return;
    }
    const uint k = span * kSpanInputs + 2u * lane;
    float a = 0.0f;
    float b = 0.0f;
    if (row < rows) {
        const uint at = row * width + k;
        const float ga = gate[at];
        const float gb = gate[at + 1u];
        a = (ga / (1.0f + exp(-ga))) * up[at];
        b = (gb / (1.0f + exp(-gb))) * up[at + 1u];
    }
    const uint2 l = dense_klogical(2u * lane);
    table[span * kSpanValues + dense_xt_offset(l.x, l.y, row)] = a;
    table[span * kSpanValues + dense_xt_offset(l.x, l.y + 1u, row)] = b;
    float s = float(a) + float(b);
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 4u);
    if ((lane & 7u) == 0u) {
        sums[(span * (kSpanSeeds / 8u) + lane / 8u) * 8u + row] =
            -float(kZeroPointOffset) * s;
    }
    const float s32 = s + simd_shuffle_xor(s, 8u);
    if ((lane & 15u) == 0u) {
        sums[dense_sums32_offset(width) +
             (span * (kSpanSums / 8u) + lane / 16u) * 8u + row] = s32;
    }
}

// SwiGLU and activation prepare for both eight-row tables.
// p = [rows, width]
kernel void swiglu_prepare_dual(device const float *gate [[buffer(0)]],
                                device const float *up [[buffer(1)]],
                                device float *table [[buffer(2)]],
                                device float *sums [[buffer(3)]],
                                constant uint *p [[buffer(4)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = p[0];
    const uint width = p[1];
    const uint idx = tg.x * 4u + sg;
    const uint span = idx >> 3u;
    const uint row_in = idx & 7u;
    const uint row = tg.y * 8u + row_in;
    if (span >= width / kSpanInputs || row >= rows) {
        return;
    }
    const uint k = span * kSpanInputs + 2u * lane;
    const uint at = row * width + k;
    const float ga = gate[at];
    const float gb = gate[at + 1u];
    const float a = (ga / (1.0f + exp(-ga))) * up[at];
    const float b = (gb / (1.0f + exp(-gb))) * up[at + 1u];
    const uint2 l = dense_klogical(2u * lane);
    device float *tab = table + ulong(tg.y) * ulong(width) * 8u;
    device float *sum = sums + ulong(tg.y) * ((width / 16u) * 8u + (width / 32u) * 8u);
    tab[span * kSpanValues + dense_xt_offset(l.x, l.y, row_in)] = a;
    tab[span * kSpanValues + dense_xt_offset(l.x, l.y + 1u, row_in)] = b;
    float s = a + b;
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 4u);
    if ((lane & 7u) == 0u) {
        sum[(span * (kSpanSeeds / 8u) + lane / 8u) * 8u + row_in] =
            -float(kZeroPointOffset) * s;
    }
    const float s32 = s + simd_shuffle_xor(s, 8u);
    if ((lane & 15u) == 0u) {
        sum[dense_sums32_offset(width) +
            (span * (kSpanSums / 8u) + lane / 16u) * 8u + row_in] = s32;
    }
}

// Wide eight-row dense projection: 128 output columns per threadgroup, each
// simdgroup taking 32 columns of one 64-row plane tile.
// p = [input_size, rows, out_stride, splits, tiles64]
kernel void dense_gemm_r8_x2(device const float *table [[buffer(0)]],
                             device const float *sums [[buffer(1)]],
                             device const uchar *plane0 [[buffer(2)]],
                             device const uint *meta [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             device float *partials [[buffer(5)]],
                             device uint *counters [[buffer(6)]],
                             constant uint *p [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint K = p[0];
    const uint rows = p[1];
    const uint stride = p[2];
    const uint splits = p[3];
    const uint tiles64 = p[4];
    const uint spans = K / kSpanInputs;
    const uint groups = K / 32u;
    const uint units = spans / 4u;
    const uint u0 = tg.y * units / splits;
    const uint u1 = (tg.y + 1u) * units / splits;
    const DenseLane l = dense_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint c = fn >> 1u;
    const uint base = tg.x * 128u + sg * 32u;
    const uint raw_tile = tg.x * 2u + (sg >> 1u);
    const uint map_lead = p[5];
    const uint map_tail = p[6];
    const uint mapped = raw_tile < map_lead ? raw_tile : (map_tail + raw_tile - map_lead);
    const uint plane_tile = min(mapped, tiles64 - 1u);
    const uint plane_row = (sg & 1u) * 32u;
    const uint limit = min(stride, tiles64 * 64u);
    threadgroup float2 coefs[4 * 128];
    threadgroup uint arrival;
    float2 *cu = coefs + sg * 128u;
    const uint first = u0 * 4u;
    device const uchar *p0[4];
    #pragma unroll
    for (uint nf = 0u; nf < 4u; ++nf) {
        const ulong at = (ulong(plane_tile) * groups + 2ul * first) * kTileRows +
                         plane_row + nf * 8u + fm;
        p0[nf] = plane0 + at * 16ul;
    }
    uint cur[4][2];
    uint nxt[4][2];
    const auto load = [&](thread uint (&ch)[4][2]) {
        #pragma unroll
        for (uint nf = 0u; nf < 4u; ++nf) {
            ch[nf][0] = *reinterpret_cast<device const uint *>(p0[nf] + 4u * c);
            ch[nf][1] = *reinterpret_cast<device const uint *>(
                p0[nf] + kTileRows * 16u + 4u * c);
        }
    };
    const device vec<float, 8> *xt =
        reinterpret_cast<device const vec<float, 8> *>(table + ulong(first) * kSpanValues);
    const device float *s32 = sums + dense_sums32_offset(K) +
                              ulong(first) * kSpanSums;
    float2 acc[4] = {float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f)};
    load(cur);
    for (uint u = u0; u < u1; ++u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint e = lane + 32u * i;
            const uint col_local = e & 31u;
            const uint j = e >> 5u;
            const uint column = plane_row + col_local;
            const uint mt = meta[(ulong(plane_tile) * (K / 64u) + (u * 4u + j)) *
                                     kTileRows + column];
            const float s = float(as_type<bfloat>(ushort(mt & 0xFFFFu)));
            const float b = float(as_type<bfloat>(ushort(mt >> 16u)));
            cu[e] = float2(s, b);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint us = 0u; us < 4u; ++us) {
            const bool more = us + 1u < 4u || u + 1u < u1;
            #pragma unroll
            for (uint nf = 0u; nf < 4u; ++nf) {
                p0[nf] += 2u * kTileRows * 16u;
            }
            if (more) {
                load(nxt);
            }
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                half2 a[4][4];
                #pragma unroll
                for (uint nf = 0u; nf < 4u; ++nf) {
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        a[nf][f] = dense_operand(cur[nf][q], f);
                    }
                }
                float2 cs[4];
                #pragma unroll
                for (uint nf = 0u; nf < 4u; ++nf) {
                    cs[nf] = cu[us * 32u + nf * 8u + fm];
                }
                const bool closes = q == 1u;
                float2 sum = float2(0.0f);
                if (closes) {
                    sum = *reinterpret_cast<device const float2 *>(s32 + 8u + fn);
                    sum += *reinterpret_cast<device const float2 *>(s32 + fn);
                }
                const vec<float, 8> bq = xt[(8u * q + fm) * 4u + c];
                #pragma unroll
                for (uint nf = 0u; nf < 4u; ++nf) {
                    float2 dot = float2(0.0f);
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        const float2 bp = reinterpret_cast<thread const float2 *>(&bq)[f];
                        dense_mma(dot, a[nf][f], bp);
                    }
                    acc[nf] = fma(dot, cs[nf].x, acc[nf]);
                    if (closes) {
                        acc[nf] = fma(sum, cs[nf].y, acc[nf]);
                    }
                }
            }
            xt += kSpanValues / 8u;
            s32 += kSpanSums;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 4u; ++nf) {
                    cur[nf][0] = nxt[nf][0];
                    cur[nf][1] = nxt[nf][1];
                }
            }
        }
    }
    if (splits > 1u) {
        device atomic_uint *counter = reinterpret_cast<device atomic_uint *>(counters + tg.x);
        #pragma unroll
        for (uint nf = 0u; nf < 4u; ++nf) {
            const uint col = base + nf * 8u + fm;
            if (col < limit) {
                device float *slot = partials + (ulong(tg.y) * 8ul + fn) * stride + col;
                slot[0] = acc[nf].x;
                slot[stride] = acc[nf].y;
            }
        }
        if (!dense_split_arrive_last(counter, splits, tid, &arrival)) {
            return;
        }
        #pragma unroll
        for (uint nf = 0u; nf < 4u; ++nf) {
            const uint col = base + nf * 8u + fm;
            if (col < limit) {
                acc[nf] = dense_split_sum(acc[nf], tg.y, splits, partials, stride, col, fn);
            }
        }
        if (tid == 0u) {
            atomic_store_explicit(counter, 0u, memory_order_relaxed);
        }
    }
    #pragma unroll
    for (uint nf = 0u; nf < 4u; ++nf) {
        const uint col = base + nf * 8u + fm;
        if (col < limit) {
            if (fn < rows) {
                out[ulong(fn) * stride + col] = acc[nf].x;
            }
            if (fn + 1u < rows) {
                out[ulong(fn + 1u) * stride + col] = acc[nf].y;
            }
        }
    }
}

// bfloat Table16 and register MMA prototype (Splash-style).
inline bfloat2 dense_operand_bf(uint word, uint f) {
    return as_type<bfloat2>(dense_pairs(word)[f] | 0x43004300u);
}

inline void dense_mma_bf(thread float2 &c, bfloat2 a, bfloat2 b) {
    simdgroup_matrix<bfloat, 8, 8> ma, mb;
    simdgroup_matrix<float, 8, 8> mc, md;
    reinterpret_cast<thread bfloat2 &>(ma.thread_elements()) = a;
    reinterpret_cast<thread bfloat2 &>(mb.thread_elements()) = b;
    reinterpret_cast<thread float2 &>(mc.thread_elements()) = c;
    simdgroup_multiply_accumulate(md, ma, mb, mc);
    c = reinterpret_cast<thread float2 &>(md.thread_elements());
}

// p = [width, x_ld, x_off, rows]
kernel void dense_prepare16_bf(device const float *input [[buffer(0)]],
                               device bfloat *table [[buffer(1)]],
                               device float *sums [[buffer(2)]],
                               constant uint *p [[buffer(3)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint width = p[0];
    const uint x_ld = p[1];
    const uint x_off = p[2] >> 2u;
    const uint rows = p[3];
    const uint idx = tg.x * 4u + sg;
    const uint span = idx >> 3u;
    const uint row = idx & 7u;
    if (span >= width / kSpanInputs) {
        return;
    }
    const uint k = span * kSpanInputs + 2u * lane;
    bfloat a = 0;
    bfloat b = 0;
    if (row < rows) {
        device const float *xr = input + x_off + ulong(row) * x_ld + k;
        a = bfloat(xr[0]);
        b = bfloat(xr[1]);
    }
    const uint2 l = dense_klogical(2u * lane);
    table[span * kSpanValues + dense_xt_offset(l.x, l.y, row)] = a;
    table[span * kSpanValues + dense_xt_offset(l.x, l.y + 1u, row)] = b;
    float s = float(a) + float(b);
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 4u);
    if ((lane & 7u) == 0u) {
        sums[(span * (kSpanSeeds / 8u) + lane / 8u) * 8u + row] =
            -float(kZeroPointOffset) * s;
    }
    const float s32 = s + simd_shuffle_xor(s, 8u);
    if ((lane & 15u) == 0u) {
        sums[dense_sums32_offset(width) +
             (span * (kSpanSums / 8u) + lane / 16u) * 8u + row] = s32;
    }
}

kernel void dense_gemm_r8_bf(device const bfloat *table [[buffer(0)]],
                             device const float *sums [[buffer(1)]],
                             device const uchar *plane0 [[buffer(2)]],
                             device const uint *meta [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             device float *partials [[buffer(5)]],
                             device uint *counters [[buffer(6)]],
                             constant uint *p [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint K = p[0];
    const uint rows = p[1];
    const uint stride = p[2];
    const uint splits = p[3];
    const uint spans = K / kSpanInputs;
    const uint groups = K / 32u;
    const uint units = spans / 4u;
    const uint u0 = tg.y * units / splits;
    const uint u1 = (tg.y + 1u) * units / splits;
    const DenseLane l = dense_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint c = fn >> 1u;
    const uint base = tg.x * kTileColumns + sg * kRegisterColumns;
    const uint map_lead = p[4];
    const uint map_tail = p[5];
    const uint plane_tile = tg.x < map_lead ? tg.x : (map_tail + tg.x - map_lead);
    const uint plane_row = base % kTileRows;
    threadgroup float2 coefs[256];
    threadgroup float4 tiled[256];
    threadgroup uint arrival;
    float2 *cu = coefs + sg * 64u;
    const uint first = u0 * 4u;
    device const uchar *p0[2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const ulong at = (ulong(plane_tile) * groups + 2ul * first) * kTileRows +
                         plane_row + nf * 8u + fm;
        p0[nf] = plane0 + at * 16ul;
    }
    uint cur[2][2];
    uint nxt[2][2];
    const auto load = [&](thread uint (&ch)[2][2]) {
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            ch[nf][0] = *reinterpret_cast<device const uint *>(p0[nf] + 4u * c);
            ch[nf][1] = *reinterpret_cast<device const uint *>(
                p0[nf] + kTileRows * 16u + 4u * c);
        }
    };
    const device float4 *table4 = reinterpret_cast<const device float4 *>(
        table + ulong(first) * kSpanValues);
    const device float *s32 = sums + dense_sums32_offset(K) +
                              ulong(first) * kSpanSums;
    float2 acc[2] = {float2(0.0f), float2(0.0f)};
    load(cur);
    for (uint u = u0; u < u1; ++u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong span_base = ulong(u - u0) * 4ul * 64ul;
        tiled[tid] = table4[span_base + tid];
        tiled[tid + 128u] = table4[span_base + tid + 128u];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint e = lane + 32u * i;
            if (e < 64u) {
                const uint col_local = e & 15u;
                const uint j = e >> 4u;
                const uint column = plane_row + col_local;
                const uint mt = meta[(ulong(plane_tile) * (K / 64u) + (u * 4u + j)) *
                                         kTileRows + column];
                const float s = float(as_type<bfloat>(ushort(mt & 0xFFFFu)));
                const float b = float(as_type<bfloat>(ushort(mt >> 16u)));
                cu[e] = float2(s, fma(-128.0f, s, b));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const bfloat *tp = reinterpret_cast<threadgroup const bfloat *>(tiled);
        #pragma unroll
        for (uint us = 0u; us < 4u; ++us) {
            const bool more = us + 1u < 4u || u + 1u < u1;
            #pragma unroll
            for (uint nf = 0u; nf < 2u; ++nf) {
                p0[nf] += 2u * kTileRows * 16u;
            }
            if (more) {
                load(nxt);
            }
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                bfloat2 a[2][4];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        a[nf][f] = dense_operand_bf(cur[nf][q], f);
                    }
                }
                float2 cs[2];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cs[nf] = cu[us * 16u + nf * 8u + fm];
                }
                const bool closes = q == 1u;
                float2 sum = float2(0.0f);
                if (closes) {
                    sum = *reinterpret_cast<device const float2 *>(s32 + 8u + fn);
                    sum += *reinterpret_cast<device const float2 *>(s32 + fn);
                }
                const uint ti = (8u * q + fm) * 4u + c;
                const vec<bfloat, 8> bq =
                    reinterpret_cast<threadgroup const vec<bfloat, 8> *>(tp)[us * 64u + ti];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    float2 dot = float2(0.0f);
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        const bfloat2 bp =
                            reinterpret_cast<thread const bfloat2 *>(&bq)[f];
                        dense_mma_bf(dot, a[nf][f], bp);
                    }
                    acc[nf] = fma(dot, cs[nf].x, acc[nf]);
                    if (closes) {
                        acc[nf] = fma(sum, cs[nf].y, acc[nf]);
                    }
                }
            }
            s32 += kSpanSums;
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cur[nf][0] = nxt[nf][0];
                    cur[nf][1] = nxt[nf][1];
                }
            }
        }
    }
    if (splits > 1u) {
        device atomic_uint *counter = reinterpret_cast<device atomic_uint *>(counters + tg.x);
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            device float *slot =
                partials + (ulong(tg.y) * 8ul + fn) * stride + col;
            slot[0] = acc[nf].x;
            slot[stride] = acc[nf].y;
        }
        if (!dense_split_arrive_last(counter, splits, tid, &arrival)) {
            return;
        }
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            acc[nf] = dense_split_sum(acc[nf], tg.y, splits, partials, stride, col, fn);
        }
        if (tid == 0u) {
            atomic_store_explicit(counter, 0u, memory_order_relaxed);
        }
    }
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const uint col = base + nf * 8u + fm;
        if (col < stride) {
            if (fn < rows) {
                out[ulong(fn) * stride + col] = acc[nf].x;
            }
            if (fn + 1u < rows) {
                out[ulong(fn + 1u) * stride + col] = acc[nf].y;
            }
        }
    }
}

#pragma clang fp reassociate(off)
inline float prep_group_sum(float value, threadgroup float *shared, uint tid, uint lsize) {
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

// RMS norm over hyper copies fused with both dense tables.
// p = [group, eps bits, copies, rows, do_add]
kernel void rmsnorm_rows_prepare_dual(device float *x [[buffer(0)]],
                                      device const float *w [[buffer(1)]],
                                      device float *out [[buffer(2)]],
                                      device const float *residual [[buffer(3)]],
                                      device float *table [[buffer(4)]],
                                      device float *sums [[buffer(5)]],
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
    const uint quads = group >> 2u;
    if (row >= rows) {
        if (rows > 8u) {
            return;
        }
        const uint width = group * copies;
        const uint row_local = row & 7u;
        device float *tab = table + ulong(row >> 3u) * ulong(width) * 8u;
        device float *sum_base = sums + ulong(row >> 3u) * ((width / 16u) * 8u + (width / 32u) * 8u);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint i = tid + r * lsize;
            if (i < quads) {
                const uint col = i * 4u;
                const uint span = copy * (group / 64u) + (col >> 6u);
                const uint u = col & 63u;
                const uint2 l0 = dense_klogical(u);
                const uint2 l1 = dense_klogical(u + 1u);
                const uint2 l2 = dense_klogical(u + 2u);
                const uint2 l3 = dense_klogical(u + 3u);
                tab[span * kSpanValues + dense_xt_offset(l0.x, l0.y, row_local)] = 0.0f;
                tab[span * kSpanValues + dense_xt_offset(l1.x, l1.y, row_local)] = 0.0f;
                tab[span * kSpanValues + dense_xt_offset(l2.x, l2.y, row_local)] = 0.0f;
                tab[span * kSpanValues + dense_xt_offset(l3.x, l3.y, row_local)] = 0.0f;
                const uint t = i & 15u;
                if ((t & 3u) == 0u) {
                    sum_base[(span * (kSpanSeeds / 8u) + t / 4u) * 8u + row_local] =
                        -float(kZeroPointOffset) * 0.0f;
                }
                if ((t & 7u) == 0u) {
                    sum_base[dense_sums32_offset(width) +
                             (span * (kSpanSums / 8u) + t / 8u) * 8u + row_local] = 0.0f;
                }
            }
        }
        return;
    }
    device float4 *x4 = reinterpret_cast<device float4 *>(x + (row * copies + copy) * group);
    device const float4 *w4 = reinterpret_cast<device const float4 *>(w + copy * group);
    device float4 *out4 = reinterpret_cast<device float4 *>(out + (row * copies + copy) * group);
    device const float4 *res4 = reinterpret_cast<device const float4 *>(residual + row * group);
    const float coef = do_add != 0u ? inject[row * copies + copy] : 0.0f;
    float4 saved[2];
    float4 acc = float4(0.0f);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint i = tid + r * lsize;
        if (i < quads) {
            float4 value = x4[i];
            if (do_add != 0u) {
                value += res4[i] * coef;
            }
            saved[r] = value;
            acc += value * value;
        }
    }
    float sum = acc.x + acc.y + acc.z + acc.w;
    const float scale = rsqrt(prep_group_sum(sum, shared, tid, lsize) / float(group) + eps);
    const uint width = group * copies;
    const uint row_local = row & 7u;
    device float *tab = table + ulong(row >> 3u) * ulong(width) * 8u;
    device float *sum_base = sums + ulong(row >> 3u) * ((width / 16u) * 8u + (width / 32u) * 8u);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint i = tid + r * lsize;
        if (i < quads) {
            if (do_add != 0u) {
                x4[i] = saved[r];
            }
            const float4 value = saved[r] * scale * w4[i];
            out4[i] = value;
            const uint col = i * 4u;
            const uint span = copy * (group / 64u) + (col >> 6u);
            const uint u = col & 63u;
            const uint2 l0 = dense_klogical(u);
            const uint2 l1 = dense_klogical(u + 1u);
            const uint2 l2 = dense_klogical(u + 2u);
            const uint2 l3 = dense_klogical(u + 3u);
            tab[span * kSpanValues + dense_xt_offset(l0.x, l0.y, row_local)] = value.x;
            tab[span * kSpanValues + dense_xt_offset(l1.x, l1.y, row_local)] = value.y;
            tab[span * kSpanValues + dense_xt_offset(l2.x, l2.y, row_local)] = value.z;
            tab[span * kSpanValues + dense_xt_offset(l3.x, l3.y, row_local)] = value.w;
            const float pairs = (value.x + value.y) + (value.z + value.w);
            const float s8 = pairs + simd_shuffle_xor(pairs, 1u);
            const float s16 = s8 + simd_shuffle_xor(s8, 2u);
            const uint t = i & 15u;
            if ((t & 3u) == 0u) {
                sum_base[(span * (kSpanSeeds / 8u) + t / 4u) * 8u + row_local] =
                    -float(kZeroPointOffset) * s16;
            }
            const float s32 = s16 + simd_shuffle_xor(s16, 4u);
            if ((t & 7u) == 0u) {
                sum_base[dense_sums32_offset(width) +
                         (span * (kSpanSums / 8u) + t / 8u) * 8u + row_local] = s32;
            }
        }
    }
}

// Batched prepare for eight-row tables, one threadgroup grid slice per group.
// p = [width, x_ld, x_off, rows]
kernel void dense_prepare16_batch(device const float *input [[buffer(0)]],
                                  device float *table [[buffer(1)]],
                                  device float *sums [[buffer(2)]],
                                  constant uint *p [[buffer(3)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint width = p[0];
    const uint x_ld = p[1];
    const uint x_off = p[2] >> 2u;
    const uint rows = p[3];
    const uint idx = tg.x * 4u + sg;
    const uint span = idx >> 3u;
    const uint row_in = idx & 7u;
    const uint row = tg.y * 8u + row_in;
    if (span >= width / kSpanInputs) {
        return;
    }
    const uint k = span * kSpanInputs + 2u * lane;
    float a = 0.0f;
    float b = 0.0f;
    if (row < rows) {
        device const float *xr = input + x_off + ulong(row) * x_ld + k;
        a = xr[0];
        b = xr[1];
    }
    const uint2 l = dense_klogical(2u * lane);
    device float *tab = table + ulong(tg.y) * ulong(width) * 8ul;
    device float *sum = sums + ulong(tg.y) * ulong(dense_sums_per_tile(width));
    tab[span * kSpanValues + dense_xt_offset(l.x, l.y, row_in)] = a;
    tab[span * kSpanValues + dense_xt_offset(l.x, l.y + 1u, row_in)] = b;
    float s = a + b;
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 4u);
    if ((lane & 7u) == 0u) {
        sum[(span * (kSpanSeeds / 8u) + lane / 8u) * 8u + row_in] =
            -float(kZeroPointOffset) * s;
    }
    const float s32 = s + simd_shuffle_xor(s, 8u);
    if ((lane & 15u) == 0u) {
        sum[dense_sums32_offset(width) +
            (span * (kSpanSums / 8u) + lane / 16u) * 8u + row_in] = s32;
    }
}

// Four eight-row groups per threadgroup, so each weight tile feeds 32 rows.
// p = [input_size, batch, out_stride, splits, map_lead, map_tail]
kernel void dense_gemm_r8_q8_g4(device const float *table [[buffer(0)]],
                                device const float *sums [[buffer(1)]],
                                device const uchar *plane0 [[buffer(2)]],
                                device const uint *meta [[buffer(3)]],
                                device float *out [[buffer(4)]],
                                device float *partials [[buffer(5)]],
                                device uint *counters [[buffer(6)]],
                                constant uint *p [[buffer(7)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint K = p[0];
    const uint batch = p[1];
    const uint stride = p[2];
    const uint splits = p[3];
    const uint group_count = (batch + 7u) / 8u;
    const uint gbase = tg.z * 4u;
    if (gbase >= group_count) {
        return;
    }
    const uint spans = K / kSpanInputs;
    const uint groups = K / 32u;
    const uint units = spans / 4u;
    const uint u0 = tg.y * units / splits;
    const uint u1 = (tg.y + 1u) * units / splits;
    const DenseLane l = dense_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint c = fn >> 1u;
    const uint map_lead = p[4];
    const uint map_tail = p[5];
    const uint base = tg.x * kTileColumns + sg * kRegisterColumns;
    const uint plane_tile = tg.x < map_lead ? tg.x : (map_tail + tg.x - map_lead);
    const uint plane_row = base % kTileRows;
    threadgroup float2 coefs[256];
    threadgroup uint arrival;
    float2 *cu = coefs + sg * 64u;
    const uint first = u0 * 4u;
    device const uchar *p0[2];
    #pragma unroll
    for (uint nf = 0u; nf < 2u; ++nf) {
        const ulong at = (ulong(plane_tile) * groups + 2ul * first) * kTileRows +
                         plane_row + nf * 8u + fm;
        p0[nf] = plane0 + at * 32ul;
    }
    uint2 cur[2][2];
    uint2 nxt[2][2];
    const auto load = [&](thread uint2 (&ch)[2][2]) {
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            ch[nf][0] = *reinterpret_cast<device const uint2 *>(p0[nf] + 8u * c);
            ch[nf][1] = *reinterpret_cast<device const uint2 *>(
                p0[nf] + kTileRows * 32u + 8u * c);
        }
    };
    const ulong sums_group = ulong(K) * 3ul / 4ul;
    const ulong table_group = ulong(K) * 8ul;
    float2 acc[4][2];
    #pragma unroll
    for (uint gg = 0u; gg < 4u; ++gg) {
        acc[gg][0] = float2(0.0f);
        acc[gg][1] = float2(0.0f);
    }
    load(cur);
    for (uint u = u0; u < u1; ++u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint e = lane + 32u * i;
            if (e < 64u) {
                const uint col_local = e & 15u;
                const uint j = e >> 4u;
                const uint column = plane_row + col_local;
                const uint mt = meta[(ulong(plane_tile) * (K / 64u) + (u * 4u + j)) *
                                         kTileRows + column];
                const float s = float(as_type<half>(ushort(mt & 0xFFFFu)));
                const float b = float(as_type<half>(ushort(mt >> 16u)));
                cu[e] = float2(s, b);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint us = 0u; us < 4u; ++us) {
            const bool more = us + 1u < 4u || u + 1u < u1;
            #pragma unroll
            for (uint nf = 0u; nf < 2u; ++nf) {
                p0[nf] += 2u * kTileRows * 32u;
            }
            if (more) {
                load(nxt);
            }
            const uint span_idx = u * 4u + us;
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                half2 a[2][4];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    #pragma unroll
                    for (uint f = 0u; f < 4u; ++f) {
                        a[nf][f] = dense_operand8(cur[nf][q], f);
                    }
                }
                float2 cs[2];
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cs[nf] = cu[us * 16u + nf * 8u + fm];
                }
                const bool closes = q == 1u;
                #pragma unroll
                for (uint gg = 0u; gg < 4u; ++gg) {
                    const uint g = gbase + gg;
                    if (g >= group_count) {
                        continue;
                    }
                    const device vec<float, 8> *xt = reinterpret_cast<device const vec<float, 8> *>(
                        table + ulong(g) * table_group + ulong(span_idx) * kSpanValues);
                    const vec<float, 8> bq = xt[(8u * q + fm) * 4u + c];
                    float2 sum = float2(0.0f);
                    if (closes) {
                        const device float *s32 = sums + ulong(g) * sums_group +
                            dense_sums32_offset(K) + ulong(span_idx) * kSpanSums;
                        sum = *reinterpret_cast<const device float2 *>(s32 + 8u + fn);
                        sum += *reinterpret_cast<const device float2 *>(s32 + fn);
                    }
                    #pragma unroll
                    for (uint nf = 0u; nf < 2u; ++nf) {
                        float2 dot = float2(0.0f);
                        #pragma unroll
                        for (uint f = 0u; f < 4u; ++f) {
                            const float2 bp =
                                reinterpret_cast<thread const float2 *>(&bq)[f];
                            dense_mma(dot, a[nf][f], bp);
                        }
                        acc[gg][nf] = fma(dot, cs[nf].x, acc[gg][nf]);
                        if (closes) {
                            acc[gg][nf] = fma(sum, cs[nf].y, acc[gg][nf]);
                        }
                    }
                }
            }
            if (more) {
                #pragma unroll
                for (uint nf = 0u; nf < 2u; ++nf) {
                    cur[nf][0] = nxt[nf][0];
                    cur[nf][1] = nxt[nf][1];
                }
            }
        }
    }
    if (splits > 1u) {
        device atomic_uint *counter = reinterpret_cast<device atomic_uint *>(
            counters + tg.x + tg.z * map_lead);
        #pragma unroll
        for (uint gg = 0u; gg < 4u; ++gg) {
            const uint g = gbase + gg;
            if (g >= group_count) {
                continue;
            }
            #pragma unroll
            for (uint nf = 0u; nf < 2u; ++nf) {
                const uint col = base + nf * 8u + fm;
                const uint row = g * 8u + fn;
                if (row < batch) {
                    device float *slot = partials +
                        (ulong(tg.y) * ulong(batch) + ulong(row)) * ulong(stride) + ulong(col);
                    slot[0] = acc[gg][nf].x;
                    if (row + 1u < batch) {
                        slot[stride] = acc[gg][nf].y;
                    }
                }
            }
        }
        if (!dense_split_arrive_last(counter, splits, tid, &arrival)) {
            return;
        }
        #pragma unroll
        for (uint gg = 0u; gg < 4u; ++gg) {
            const uint g = gbase + gg;
            if (g >= group_count) {
                continue;
            }
            #pragma unroll
            for (uint nf = 0u; nf < 2u; ++nf) {
                const uint col = base + nf * 8u + fm;
                const uint row = g * 8u + fn;
                if (row >= batch) {
                    continue;
                }
                float2 total = float2(0.0f);
                for (uint s = 0u; s < splits; ++s) {
                    float2 other = acc[gg][nf];
                    if (s != tg.y) {
                        device const float *slot = partials +
                            (ulong(s) * ulong(batch) + ulong(row)) * ulong(stride) + ulong(col);
                        other = float2(slot[0], row + 1u < batch ? slot[stride] : 0.0f);
                    }
                    total += other;
                }
                acc[gg][nf] = total;
            }
        }
        if (tid == 0u) {
            atomic_store_explicit(counter, 0u, memory_order_relaxed);
        }
    }
    #pragma unroll
    for (uint gg = 0u; gg < 4u; ++gg) {
        const uint g = gbase + gg;
        if (g >= group_count) {
            continue;
        }
        #pragma unroll
        for (uint nf = 0u; nf < 2u; ++nf) {
            const uint col = base + nf * 8u + fm;
            const uint row = g * 8u + fn;
            if (col < stride) {
                if (row < batch) {
                    out[ulong(row) * ulong(stride) + ulong(col)] = acc[gg][nf].x;
                }
                if (row + 1u < batch) {
                    out[ulong(row + 1u) * ulong(stride) + ulong(col)] = acc[gg][nf].y;
                }
            }
        }
    }
}

// Tree RMS norm over the hyper copies without the tiled GEMM table.
// p = [group, eps_bits, copies, rows, do_add]
kernel void rmsnorm_rows_tree_raw(device float *x [[buffer(0)]],
                                  device const float *w [[buffer(1)]],
                                  device float *out [[buffer(2)]],
                                  device const float *residual [[buffer(3)]],
                                  device const float *inject [[buffer(4)]],
                                  constant uint *p [[buffer(5)]],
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
    if (row >= rows) return;
    const uint quads = group >> 2u;
    device float4 *x4 = reinterpret_cast<device float4 *>(x + (row * copies + copy) * group);
    device const float4 *w4 = reinterpret_cast<device const float4 *>(w + copy * group);
    device float4 *out4 = reinterpret_cast<device float4 *>(out + (row * copies + copy) * group);
    device const float4 *res4 = reinterpret_cast<device const float4 *>(residual + row * group);
    const float coef = do_add != 0u ? inject[row * copies + copy] : 0.0f;
    float4 saved[2];
    float4 acc = float4(0.0f);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint i = tid + r * lsize;
        if (i < quads) {
            float4 value = x4[i];
            if (do_add != 0u) value += res4[i] * coef;
            saved[r] = value;
            acc += value * value;
        }
    }
    float sum = acc.x + acc.y + acc.z + acc.w;
    const float scale = rsqrt(prep_group_sum(sum, shared, tid, lsize) / float(group) + eps);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint i = tid + r * lsize;
        if (i < quads) {
            if (do_add != 0u) x4[i] = saved[r];
            out4[i] = saved[r] * scale * w4[i];
        }
    }
}
