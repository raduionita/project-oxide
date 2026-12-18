// Small-M dense projections: 4-bit weights decode into a half stage and MPP
// computes 8, 16, 24 or 32 rows across two 32-column simdgroups.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float q4s_bf16(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

struct Q4SmallRaw {
    uint4 w;
    ushort s;
    ushort b;
};

inline Q4SmallRaw q4s_load(device const uint *wrow, device const ushort *srow,
                           device const ushort *brow, uint k0, bool live) {
    Q4SmallRaw r;
    r.w = uint4(0u);
    r.s = 0u;
    r.b = 0u;
    if (live) {
        r.w = *reinterpret_cast<device const uint4 *>(wrow + (k0 >> 3u));
        const uint group = k0 >> 6u;
        r.s = srow[group];
        r.b = brow[group];
    }
    return r;
}

inline void q4s_dequant(Q4SmallRaw raw, threadgroup half *dst) {
    const half sc = half(q4s_bf16(raw.s));
    const half bi = half(q4s_bf16(raw.b));
    const half2 sc2 = half2(sc);
    const half2 bi2 = half2(bi);
    const uint ws[4] = {raw.w.x, raw.w.y, raw.w.z, raw.w.w};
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
        const half2 o0 = fma(c0, sc2, bi2);
        const half2 o1 = fma(c1, sc2, bi2);
        const half2 o2 = fma(c2, sc2, bi2);
        const half2 o3 = fma(c3, sc2, bi2);
        const uint4 out = uint4(as_type<uint>(o0), as_type<uint>(o1),
                                as_type<uint>(o2), as_type<uint>(o3));
        *reinterpret_cast<threadgroup uint4 *>(dst + wi * 8u) = out;
    }
}

template <uint RE>
inline void q4s_run(device float *x, device const uint *packed,
                    device const ushort *scales, device const ushort *biases,
                    device float *y, uint cols, uint nrows, uint batch, uint ld,
                    uint x_ld, uint begin, uint finish, uint slice_off,
                    uint tile, uint sg, uint lane, threadgroup half *stage) {
    const uint steps = finish > begin ? (finish - begin) >> 5u : 0u;
    const uint n0 = tile * 64u + sg * 32u;
    const uint wrow = n0 + lane;
    const bool live = wrow < nrows;
    const uint words = cols >> 3u;
    const uint groups = cols >> 6u;
    device const uint *wp = packed + ulong(wrow) * words;
    device const ushort *sp = scales + ulong(wrow) * groups;
    device const ushort *bp = biases + ulong(wrow) * groups;
    threadgroup half *mystage = stage + sg * (2u * 32u * 32u);
    Q4SmallRaw raw = q4s_load(wp, sp, bp, begin, live && steps > 0u);
    q4s_dequant(raw, mystage + lane * 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(RE, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto at = tensor(x, dextents<int, 2>{int(cols), int(RE)},
                     array<int, 2>{1, int(x_ld)});
    auto a_first = at.template slice<32, int(RE)>(int(begin), 0);
    auto bt_first = tensor(mystage, dextents<int, 2>{32, 32},
                           array<int, 2>{1, 32}).slice<32, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        decltype(a_first), decltype(bt_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        const uint k0 = begin + t * 32u;
        Q4SmallRaw next = raw;
        if (t + 1u < steps) next = q4s_load(wp, sp, bp, k0 + 32u, live);
        auto a0 = at.template slice<32, int(RE)>(int(k0), 0);
        auto bt = tensor(mystage + buf * (32u * 32u), dextents<int, 2>{32, 32},
                         array<int, 2>{1, 32});
        auto b0 = bt.slice<32, 32>(0, 0);
        op.run(a0, b0, acc);
        if (t + 1u < steps) {
            q4s_dequant(next, mystage + (buf ^ 1u) * (32u * 32u) + lane * 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        raw = next;
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint row = uint(ids[1]);
        const uint col = n0 + uint(ids[0]);
        if (row < batch && col < ld && col < nrows) {
            y[ulong(slice_off) + ulong(row) * ld + col] = acc[i];
        }
    }
}

kernel void gemm_q4_small(device float *x [[buffer(0)]],
                          device const uint *packed [[buffer(1)]],
                          device const ushort *scales [[buffer(2)]],
                          device const ushort *biases [[buffer(3)]],
                          device float *y [[buffer(4)]],
                          constant uint *p [[buffer(5)]],
                          threadgroup half *stage [[threadgroup(0)]],
                          uint3 tgid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint nrows = p[1];
    const uint batch = p[2];
    const uint ld = p[3];
    const uint x_ld = p[4];
    const uint kspan = p[5];
    const uint kstride = p[6];
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    const uint slice_off = tgid.z * kstride;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    if (batch <= 8u) {
        q4s_run<8>(x, packed, scales, biases, y, cols, nrows, batch, ld, x_ld, begin, finish, slice_off, tgid.x, sg, lane, stage);
    } else if (batch <= 16u) {
        q4s_run<16>(x, packed, scales, biases, y, cols, nrows, batch, ld, x_ld, begin, finish, slice_off, tgid.x, sg, lane, stage);
    } else if (batch <= 24u) {
        q4s_run<24>(x, packed, scales, biases, y, cols, nrows, batch, ld, x_ld, begin, finish, slice_off, tgid.x, sg, lane, stage);
    } else {
        q4s_run<32>(x, packed, scales, biases, y, cols, nrows, batch, ld, x_ld, begin, finish, slice_off, tgid.x, sg, lane, stage);
    }
}
