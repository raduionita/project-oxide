#include <metal_stdlib>
using namespace metal;

// The prefill tile with half weights instead of 4-bit ones, so the dequant cost
// can be isolated: nothing here does a nibble extract, a scale or a bias add.
kernel void gemm_f16_m64n128_k32d(device const half *w [[buffer(0)]],
                                  device const float *x [[buffer(1)]],
                                  device float *y [[buffer(2)]],
                                  constant uint &cols [[buffer(3)]],
                                  constant uint &rows [[buffer(4)]],
                                  constant uint &batch [[buffer(5)]],
                                  constant uint &ld [[buffer(6)]],
                                  constant uint &x_ld [[buffer(7)]],
                                  constant uint &kspan [[buffer(8)]],
                                  constant uint &kstride [[buffer(9)]],
                                  threadgroup half *tile [[threadgroup(0)]],
                                  uint3 tgid [[threadgroup_position_in_grid]],
                                  uint tp [[thread_index_in_threadgroup]]) {
    const uint sgid = tp >> 5u;
    const uint nwidth = 128u;
    const uint wstride = nwidth + 1u;
    const uint mwidth = 64u;
    const uint kstep = 32u;
    const uint n0 = tgid.x * nwidth;
    const uint m0 = tgid.y * mwidth;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint steps = (finish - begin + kstep - 1u) / kstep;
    threadgroup half *w_tile = tile;
    threadgroup half *x_tile = tile + 2u * wstride * kstep;

    auto load = [&](uint t, uint buf) {
        const uint k0 = begin + t * kstep;
        if (tp < nwidth) {
            const uint n = tp;
            half4 w4[8];
            #pragma unroll
            for (uint q = 0u; q < 8u; ++q) {
                w4[q] = half4(0.0h);
            }
            if (n0 + n < rows && k0 < finish) {
                // A 32-wide stage is 64 bytes, so the row load is naturally aligned.
                device const half4 *src = reinterpret_cast<device const half4 *>(w + (n0 + n) * cols + k0);
                #pragma unroll
                for (uint q = 0u; q < 8u; ++q) {
                    w4[q] = src[q];
                }
            }
            // The MMA reads weights transposed, so the stage is stored [k][n].
            #pragma unroll
            for (uint q = 0u; q < 8u; ++q) {
                threadgroup half *dst = &w_tile[buf * wstride * kstep + (q * 4u) * wstride + n];
                dst[0u * wstride] = w4[q].x;
                dst[1u * wstride] = w4[q].y;
                dst[2u * wstride] = w4[q].z;
                dst[3u * wstride] = w4[q].w;
            }
        }
        // Eight activation values per thread cover the 64x32 tile.
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint at = tp + i * 256u;
            const uint m = at >> 5u;
            const uint kk = at & 31u;
            half v = 0.0h;
            if (m0 + m < batch && k0 + kk < finish) {
                v = half(x[(m0 + m) * x_ld + k0 + kk]);
            }
            x_tile[buf * mwidth * kstep + m * kstep + kk] = v;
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

// Repacks one 4-bit matrix into half so a later pass can skip the dequant.
kernel void unpack_q4_half(device const uint *packed [[buffer(0)]],
                           device const half *scales [[buffer(1)]],
                           device const half *biases [[buffer(2)]],
                           device half *out [[buffer(3)]],
                           constant uint &cols [[buffer(4)]],
                           constant uint &group [[buffer(5)]],
                           constant uint &count [[buffer(6)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= count) {
        return;
    }
    const uint row = gid / cols;
    const uint col = gid % cols;
    const uint word = packed[row * (cols >> 3u) + (col >> 3u)];
    const uint q = (word >> (4u * (col & 7u))) & 0xFu;
    const uint at = row * (cols / group) + col / group;
    out[gid] = half(q) * scales[at] + biases[at];
}
