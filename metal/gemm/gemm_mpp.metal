// Affine 4-bit GEMM on the tensor pipeline (Apple9 and later).
//
// The simdgroup_matrix tile next door spends its issue slots building a
// dequantized stage. This one hands the multiply to matmul2d, so the tile is a
// plain half stage built with half4 stores and the multiply runs on the tensor
// units instead of on 64 explicit MMA calls.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void gemm_q4_mpp_m64n128_k32(device const uint *packed [[buffer(0)]],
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
                                   threadgroup half *stage [[threadgroup(0)]],
                                   uint3 tgid [[threadgroup_position_in_grid]],
                                   uint tp [[thread_index_in_threadgroup]]) {
    const uint nwidth = 128u;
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
    // Two buffers of activation stage then weight stage, so the next slice fills while this one runs.
    threadgroup half *sbuf[2] = {stage, stage + mwidth * kstep + nwidth * kstep};
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> a0(
        sbuf[0], dextents<int, 2>{int(kstep), int(mwidth)}, array<int, 2>{1, int(kstep)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> b0(
        sbuf[0] + mwidth * kstep, dextents<int, 2>{int(kstep), int(nwidth)},
        array<int, 2>{1, int(kstep)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> a1(
        sbuf[1], dextents<int, 2>{int(kstep), int(mwidth)}, array<int, 2>{1, int(kstep)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> b1(
        sbuf[1] + mwidth * kstep, dextents<int, 2>{int(kstep), int(nwidth)},
        array<int, 2>{1, int(kstep)});
    constexpr auto desc = matmul2d_descriptor(64, 128, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto a = a0.slice(0, 0);
    auto b = b0.slice(0, 0);
    auto a_alt = a1.slice(0, 0);
    auto b_alt = b1.slice(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    // Apple9 drops the initial values of a cooperative tensor, so zero it here.
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }

    // One row and eight k per thread for the activations, one row and sixteen for the weights.
    const uint mrow = tp & 63u;
    const uint xk = (tp >> 6u) * 8u;
    const uint wrow = tp & 127u;
    const uint wk = (tp >> 7u) * 16u;

    auto load = [&](uint t, uint buf) {
        const uint k0 = begin + t * kstep;
        threadgroup half *xt = sbuf[buf];
        threadgroup half *wt = sbuf[buf] + mwidth * kstep;
        // The activation stage mirrors the old path, so the halves match bit for bit.
        const bool live = m0 + mrow < batch && k0 + xk < finish;
        const uint at = live ? (m0 + mrow) * x_ld + k0 + xk : 0u;
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            half4 v = half4(0.0h);
            if (live) {
                v.x = half(x[at + h * 4u]);
                v.y = half(x[at + h * 4u + 1u]);
                v.z = half(x[at + h * 4u + 2u]);
                v.w = half(x[at + h * 4u + 3u]);
            }
            *reinterpret_cast<threadgroup half4 *>(&xt[mrow * kstep + xk + h * 4u]) = v;
        }
        uint w[2] = {0u, 0u};
        half s = 0.0h;
        half bias = 0.0h;
        if (n0 + wrow < rows && k0 + wk < finish) {
            const uint from = (k0 + wk) >> 3u;
            w[0] = packed[(n0 + wrow) * words + from];
            w[1] = packed[(n0 + wrow) * words + from + 1u];
            s = scales[(n0 + wrow) * groups + (k0 + wk) / group];
            bias = biases[(n0 + wrow) * groups + (k0 + wk) / group];
        }
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            half4 v;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint j = h * 4u + i;
                const uint bits = j < 8u ? w[0] : w[1];
                const half q = half((bits >> (4u * (j & 7u))) & 0xFu);
                v[i] = q * s + bias;
            }
            *reinterpret_cast<threadgroup half4 *>(&wt[wrow * kstep + wk + h * 4u]) = v;
        }
    };

    load(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        // The next slice is issued before the multiply, so its latency hides behind the tensor op.
        if (t + 1u < steps) {
            load(t + 1u, buf ^ 1u);
        }
        if (buf == 0u) {
            op.run(a, b, acc);
        } else {
            op.run(a_alt, b_alt, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // A full tile goes straight out through the tensor store, a partial one walks the indexes.
    const bool full = n0 + nwidth <= ld && m0 + mwidth <= batch;
    if (full) {
        tensor<device float, dextents<int, 2>, tensor_inline> c_all(
            y + tgid.z * kstride + m0 * ld + n0, dextents<int, 2>{int(nwidth), int(mwidth)},
            array<int, 2>{1, int(ld)});
        auto c = c_all.slice(0, 0);
        acc.store(c);
        return;
    }
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        const auto ids = acc.get_multidimensional_index(i);
        const uint yrow = m0 + uint(ids[1]);
        const uint ycol = n0 + uint(ids[0]);
        if (yrow < batch && ycol < ld) {
            y[tgid.z * kstride + yrow * ld + ycol] = acc[i];
        }
    }
}
