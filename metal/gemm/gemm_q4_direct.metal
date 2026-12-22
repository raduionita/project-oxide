// Direct half-weight dense path: dense projections repack once to [N][K] half
// and MPP reads the weight operand straight from device memory.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// One thread per packed uint word (eight codes), widened and rounded to half.
kernel void unpack_q4_half_bf16(device const uint *packed [[buffer(0)]],
                                device const ushort *scales [[buffer(1)]],
                                device const ushort *biases [[buffer(2)]],
                                device half *out [[buffer(3)]],
                                constant uint &cols [[buffer(4)]],
                                constant uint &group [[buffer(5)]],
                                constant uint &words [[buffer(6)]],
                                constant uint &dst_words [[buffer(7)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= dst_words) {
        return;
    }
    if (gid >= words) {
        device half2 *zero = reinterpret_cast<device half2 *>(out + ulong(gid) * 8u);
        zero[0] = half2(0.0h);
        zero[1] = half2(0.0h);
        zero[2] = half2(0.0h);
        zero[3] = half2(0.0h);
        return;
    }
    const uint words_per_row = cols >> 3u;
    const uint row = gid / words_per_row;
    const uint wi = gid - row * words_per_row;
    const uint w = packed[gid];
    const uint side = row * (cols / group) + (wi << 3u) / group;
    const float sc = bf16_to_f32(scales[side]);
    const float bi = bf16_to_f32(biases[side]);
    const uint p0 = (w & 0xFu) | ((w & 0xF0u) << 12u);
    const uint p1 = ((w >> 8u) & 0xFu) | (((w >> 8u) & 0xF0u) << 12u);
    const uint p2 = ((w >> 16u) & 0xFu) | (((w >> 16u) & 0xF0u) << 12u);
    const uint p3 = ((w >> 24u) & 0xFu) | (((w >> 24u) & 0xF0u) << 12u);
    const float2 f0 = float2(as_type<half2>(p0 | 0x64006400u) - half2(1024.0h));
    const float2 f1 = float2(as_type<half2>(p1 | 0x64006400u) - half2(1024.0h));
    const float2 f2 = float2(as_type<half2>(p2 | 0x64006400u) - half2(1024.0h));
    const float2 f3 = float2(as_type<half2>(p3 | 0x64006400u) - half2(1024.0h));
    device half2 *dst = reinterpret_cast<device half2 *>(out + ulong(gid) * 8u);
    dst[0] = half2(f0.x * sc + bi, f0.y * sc + bi);
    dst[1] = half2(f1.x * sc + bi, f1.y * sc + bi);
    dst[2] = half2(f2.x * sc + bi, f2.y * sc + bi);
    dst[3] = half2(f3.x * sc + bi, f3.y * sc + bi);
}

// Dense GEMM with device half weights; same tiling and slice contract as the
// staged 64x64x64 tile.
kernel void gemm_q4_half_direct(device float *x [[buffer(0)]],
                                device half *w [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                constant uint &cols [[buffer(3)]],
                                constant uint &rows [[buffer(4)]],
                                constant uint &batch [[buffer(5)]],
                                constant uint &ld [[buffer(6)]],
                                constant uint &x_ld [[buffer(7)]],
                                constant uint &kspan [[buffer(8)]],
                                constant uint &kstride [[buffer(9)]],
                                uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 64u;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + ulong(n0) * cols, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_first = at.slice<64, 64>(0, 0);
    auto b_first = bt.slice<64, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k0 = begin; k0 < finish; k0 += 64u) {
        auto a = at.slice<64, 64>(int(k0), 0);
        auto b = bt.slice<64, 64>(int(k0), 0);
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[ulong(tgid.z) * kstride + m * ld + n] = acc[i];
        }
    }
}

// 32x32 dense GEMM tile: one simdgroup per tile reaches higher MPP throughput.
kernel void gemm_q4_half_direct32(device float *x [[buffer(0)]],
                                  device half *w [[buffer(1)]],
                                  device float *y [[buffer(2)]],
                                  constant uint &cols [[buffer(3)]],
                                  constant uint &rows [[buffer(4)]],
                                  constant uint &batch [[buffer(5)]],
                                  constant uint &ld [[buffer(6)]],
                                  constant uint &x_ld [[buffer(7)]],
                                  constant uint &kspan [[buffer(8)]],
                                  constant uint &kstride [[buffer(9)]],
                                  uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint m0 = tgid.x * 32u;
    const uint n0 = tgid.y * 32u;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    auto at = tensor(x + ulong(m0) * x_ld, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + ulong(n0) * cols, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a_first = at.slice<32, 32>(0, 0);
    auto b_first = bt.slice<32, 32>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k0 = begin; k0 < finish; k0 += 32u) {
        auto a = at.slice<32, 32>(int(k0), 0);
        auto b = bt.slice<32, 32>(int(k0), 0);
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[ulong(tgid.z) * kstride + ulong(m) * ld + n] = acc[i];
        }
    }
    (void)rows;
}

// Fused hyper-connection up projection and mix reading half weights directly.
kernel void gemm_half_hyper_up_mix(device half *w [[buffer(0)]],
                                   device float *x [[buffer(1)]],
                                   device const float *normed [[buffer(2)]],
                                   device float *mixed [[buffer(3)]],
                                   device half *mixed_half [[buffer(4)]],
                                   device const uint *p [[buffer(5)]],
                                   uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint cols = p[0];
    const uint rows = p[1];
    const uint batch = p[2];
    const uint x_ld = p[3];
    const uint hidden = p[4];
    const uint wide = p[5];
    const uint hc = p[6];
    const uint h0 = tgid.x * 64u;
    const uint m0 = tgid.y * 64u;
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(x_ld)});
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_first = at.slice<64, 64>(0, 0);
    auto bt_zero = tensor(w + ulong(h0) * cols, dextents<int, 2>{int(cols), 64},
                          array<int, 2>{1, int(cols)});
    auto b_zero = bt_zero.slice<64, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_zero), float>();
    float sum[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) sum[i] = 0.0f;
    for (uint copy = 0u; copy < hc; ++copy) {
        const uint copy_n0 = copy * hidden + h0;
        auto bt = tensor(w + ulong(copy_n0) * cols, dextents<int, 2>{int(cols), 64},
                         array<int, 2>{1, int(cols)});
        #pragma unroll
        for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        for (uint k0 = 0u; k0 < cols; k0 += 64u) {
            auto a = at.slice<64, 64>(int(k0), 0);
            auto b = bt.slice<64, 64>(int(k0), 0);
            op.run(a, b, acc);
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

// Repacks a hyper up projection into 16-hidden-column interleaved tiles so one
// 64-column matmul covers all four copies.
kernel void unpack_q4_half_hyper_bf16(device const uint *packed [[buffer(0)]],
                                      device const ushort *scales [[buffer(1)]],
                                      device const ushort *biases [[buffer(2)]],
                                      device half *out [[buffer(3)]],
                                      constant uint &cols [[buffer(4)]],
                                      constant uint &group [[buffer(5)]],
                                      constant uint &hidden [[buffer(6)]],
                                      constant uint &words_total [[buffer(7)]],
                                      uint gid [[thread_position_in_grid]]) {
    if (gid >= words_total) {
        return;
    }
    const uint words_per_row = cols >> 3u;
    const uint row = gid / words_per_row;
    const uint wi = gid - row * words_per_row;
    const uint copy = row / hidden;
    const uint h = row - copy * hidden;
    const uint block = h >> 4u;
    const uint rem = h & 15u;
    const uint dst_row = block * 64u + copy * 16u + rem;
    const uint w = packed[gid];
    const uint side = row * (cols / group) + (wi << 3u) / group;
    const float sc = bf16_to_f32(scales[side]);
    const float bi = bf16_to_f32(biases[side]);
    const uint p0 = (w & 0xFu) | ((w & 0xF0u) << 12u);
    const uint p1 = ((w >> 8u) & 0xFu) | (((w >> 8u) & 0xF0u) << 12u);
    const uint p2 = ((w >> 16u) & 0xFu) | (((w >> 16u) & 0xF0u) << 12u);
    const uint p3 = ((w >> 24u) & 0xFu) | (((w >> 24u) & 0xF0u) << 12u);
    const float2 f0 = float2(as_type<half2>(p0 | 0x64006400u) - half2(1024.0h));
    const float2 f1 = float2(as_type<half2>(p1 | 0x64006400u) - half2(1024.0h));
    const float2 f2 = float2(as_type<half2>(p2 | 0x64006400u) - half2(1024.0h));
    const float2 f3 = float2(as_type<half2>(p3 | 0x64006400u) - half2(1024.0h));
    device half2 *dst = reinterpret_cast<device half2 *>(out + ulong(dst_row) * cols + wi * 8u);
    dst[0] = half2(f0.x * sc + bi, f0.y * sc + bi);
    dst[1] = half2(f1.x * sc + bi, f1.y * sc + bi);
    dst[2] = half2(f2.x * sc + bi, f2.y * sc + bi);
    dst[3] = half2(f3.x * sc + bi, f3.y * sc + bi);
}

// Hyper up over the interleaved half layout: one 32x64 tile covers 16
// hidden columns of all four copies, then the epilogue folds the gates.
kernel void gemm_half_hyper_up_mix2(device half *w [[buffer(0)]],
                                    device half *x [[buffer(1)]],
                                    device const half *normed [[buffer(2)]],
                                    device float *mixed [[buffer(3)]],
                                    device half *mixed_half [[buffer(4)]],
                                    constant uint *p [[buffer(5)]],
                                    threadgroup float *gates [[threadgroup(0)]],
                                    uint3 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint batch = p[2];
    const uint x_ld = p[3];
    const uint hidden = p[4];
    const uint wide = p[5];
    const uint hc = p[6];
    const uint h0 = tgid.x * 16u;
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 32u;
    auto at = tensor(x + ulong(m0) * x_ld, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + ulong(n0) * cols, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto a0 = at.slice<32, 32>(0, 0);
    auto b0 = bt.slice<32, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k0 = 0u; k0 < cols; k0 += 32u) {
        auto a = at.slice<32, 32>(int(k0), 0);
        auto b = bt.slice<32, 64>(int(k0), 0);
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint i = tid; i < 32u * 64u; i += 64u) {
        gates[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint row = uint(ids[1]);
        const uint col = uint(ids[0]);
        gates[row * 64u + col] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32u * 16u; i += 64u) {
        const uint row = i >> 4u;
        const uint rem = i & 15u;
        const uint m = m0 + row;
        if (m >= batch) continue;
        const uint h = h0 + rem;
        float sum = 0.0f;
        for (uint copy = 0u; copy < hc; ++copy) {
            const float up = gates[row * 64u + copy * 16u + rem];
            const float gate = 1.0f / (1.0f + exp(-up));
            sum = fma(gate, float(normed[m * wide + copy * hidden + h]), sum);
        }
        const float value = sum * (1.0f / float(hc));
        mixed[m * hidden + h] = value;
        mixed_half[m * hidden + h] = half(value);
    }
}

// Tail 16-column tile for the rare output widths not whole 64-column tiles.
kernel void gemm_q4_half_direct_n16(device float *x [[buffer(0)]],
                                    device half *w [[buffer(1)]],
                                    device float *y [[buffer(2)]],
                                    constant uint &cols [[buffer(3)]],
                                    constant uint &nlimit [[buffer(4)]],
                                    constant uint &batch [[buffer(5)]],
                                    constant uint &ld [[buffer(6)]],
                                    constant uint &x_ld [[buffer(7)]],
                                    constant uint &kspan [[buffer(8)]],
                                    constant uint &kstride [[buffer(9)]],
                                    constant uint &col0 [[buffer(10)]],
                                    uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint m0 = tgid.y * 64u;
    const uint n0 = col0;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + ulong(n0) * cols, dextents<int, 2>{int(cols), 16},
                     array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(64, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_first = at.slice<64, 64>(0, 0);
    auto b_first = bt.slice<64, 16>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k0 = begin; k0 < finish; k0 += 64u) {
        auto a = at.slice<64, 64>(int(k0), 0);
        auto b = bt.slice<64, 16>(int(k0), 0);
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld && n < nlimit) {
            y[ulong(tgid.z) * kstride + m * ld + n] = acc[i];
        }
    }
}

// Half-input variant of gemm_q4_half_direct32: both operands are half.
kernel void gemm_q4_half_direct32_h(device half *x [[buffer(0)]],
                                    device half *w [[buffer(1)]],
                                    device float *y [[buffer(2)]],
                                    constant uint &cols [[buffer(3)]],
                                    constant uint &rows [[buffer(4)]],
                                    constant uint &batch [[buffer(5)]],
                                    constant uint &ld [[buffer(6)]],
                                    constant uint &x_ld [[buffer(7)]],
                                    constant uint &kspan [[buffer(8)]],
                                    constant uint &kstride [[buffer(9)]],
                                    uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint m0 = tgid.x * 32u;
    const uint n0 = tgid.y * 32u;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    auto at = tensor(x + ulong(m0) * x_ld, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + ulong(n0) * cols, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a_first = at.slice<32, 32>(0, 0);
    auto b_first = bt.slice<32, 32>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k0 = begin; k0 < finish; k0 += 32u) {
        auto a = at.slice<32, 32>(int(k0), 0);
        auto b = bt.slice<32, 32>(int(k0), 0);
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[ulong(tgid.z) * kstride + ulong(m) * ld + n] = acc[i];
        }
    }
    (void)rows;
}

// Half-input variant of the 64x64 variant.
kernel void gemm_q4_half_direct_h(device half *x [[buffer(0)]],
                                  device half *w [[buffer(1)]],
                                  device float *y [[buffer(2)]],
                                  constant uint &cols [[buffer(3)]],
                                  constant uint &rows [[buffer(4)]],
                                  constant uint &batch [[buffer(5)]],
                                  constant uint &ld [[buffer(6)]],
                                  constant uint &x_ld [[buffer(7)]],
                                  constant uint &kspan [[buffer(8)]],
                                  constant uint &kstride [[buffer(9)]],
                                  uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 64u;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + ulong(n0) * cols, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_first = at.slice<64, 64>(0, 0);
    auto b_first = bt.slice<64, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k0 = begin; k0 < finish; k0 += 64u) {
        auto a = at.slice<64, 64>(int(k0), 0);
        auto b = bt.slice<64, 64>(int(k0), 0);
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[ulong(tgid.z) * kstride + m * ld + n] = acc[i];
        }
    }
    (void)rows;
}

// bfloat-input variant of direct32.
kernel void gemm_q4_half_direct32_bf(device bfloat *x [[buffer(0)]],
                                     device half *w [[buffer(1)]],
                                     device float *y [[buffer(2)]],
                                     constant uint &cols [[buffer(3)]],
                                     constant uint &rows [[buffer(4)]],
                                     constant uint &batch [[buffer(5)]],
                                     constant uint &ld [[buffer(6)]],
                                     constant uint &x_ld [[buffer(7)]],
                                     constant uint &kspan [[buffer(8)]],
                                     constant uint &kstride [[buffer(9)]],
                                     uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint m0 = tgid.x * 32u;
    const uint n0 = tgid.y * 32u;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    auto at = tensor(x + ulong(m0) * x_ld, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + ulong(n0) * cols, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a_first = at.slice<32, 32>(0, 0);
    auto b_first = bt.slice<32, 32>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k0 = begin; k0 < finish; k0 += 32u) {
        auto a = at.slice<32, 32>(int(k0), 0);
        auto b = bt.slice<32, 32>(int(k0), 0);
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[ulong(tgid.z) * kstride + ulong(m) * ld + n] = acc[i];
        }
    }
    (void)rows;
}


// Half-input tail 16-column tile.
kernel void gemm_q4_half_direct_n16_h(device half *x [[buffer(0)]],
                                      device half *w [[buffer(1)]],
                                      device float *y [[buffer(2)]],
                                      constant uint &cols [[buffer(3)]],
                                      constant uint &nlimit [[buffer(4)]],
                                      constant uint &batch [[buffer(5)]],
                                      constant uint &ld [[buffer(6)]],
                                      constant uint &x_ld [[buffer(7)]],
                                      constant uint &kspan [[buffer(8)]],
                                      constant uint &kstride [[buffer(9)]],
                                      constant uint &col0 [[buffer(10)]],
                                      uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint m0 = tgid.y * 64u;
    const uint n0 = col0;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    auto at = tensor(x + m0 * x_ld, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + ulong(n0) * cols, dextents<int, 2>{int(cols), 16},
                     array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(64, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_first = at.slice<64, 64>(0, 0);
    auto b_first = bt.slice<64, 16>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k0 = begin; k0 < finish; k0 += 64u) {
        auto a = at.slice<64, 64>(int(k0), 0);
        auto b = bt.slice<64, 16>(int(k0), 0);
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld && n < nlimit) {
            y[ulong(tgid.z) * kstride + ulong(m) * ld + n] = acc[i];
        }
    }
}

// Float-input hyper up mix for isolation testing.
kernel void gemm_half_hyper_up_mix2_f(device half *w [[buffer(0)]],
                                      device float *x [[buffer(1)]],
                                      device const float *normed [[buffer(2)]],
                                      device float *mixed [[buffer(3)]],
                                      device half *mixed_half [[buffer(4)]],
                                      constant uint *p [[buffer(5)]],
                                      threadgroup float *gates [[threadgroup(0)]],
                                      uint3 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint batch = p[2];
    const uint x_ld = p[3];
    const uint hidden = p[4];
    const uint wide = p[5];
    const uint hc = p[6];
    const uint h0 = tgid.x * 16u;
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 32u;
    auto at = tensor(x + ulong(m0) * x_ld, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + ulong(n0) * cols, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto a0 = at.slice<32, 32>(0, 0);
    auto b0 = bt.slice<32, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k0 = 0u; k0 < cols; k0 += 32u) {
        auto a = at.slice<32, 32>(int(k0), 0);
        auto b = bt.slice<32, 64>(int(k0), 0);
        op.run(a, b, acc);
    }
    for (uint i = tid; i < 32u * 64u; i += 64u) {
        gates[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint row = uint(ids[1]);
        const uint col = uint(ids[0]);
        gates[row * 64u + col] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32u * 16u; i += 64u) {
        const uint row = i >> 4u;
        const uint rem = i & 15u;
        const uint m = m0 + row;
        if (m >= batch) continue;
        const uint h = h0 + rem;
        float sum = 0.0f;
        for (uint copy = 0u; copy < hc; ++copy) {
            const float up = gates[row * 64u + copy * 16u + rem];
            const float gate = 1.0f / (1.0f + exp(-up));
            sum = fma(gate, normed[m * wide + copy * hidden + h], sum);
        }
        const float value = sum * (1.0f / float(hc));
        mixed[m * hidden + h] = value;
        mixed_half[m * hidden + h] = half(value);
    }
}

// Half-input hyper-up mix for 16-row blocks.
kernel void gemm_half_hyper_up_mix2_f16(device half *w [[buffer(0)]],
                                        device float *x [[buffer(1)]],
                                        device const float *normed [[buffer(2)]],
                                        device float *mixed [[buffer(3)]],
                                        device half *mixed_half [[buffer(4)]],
                                        constant uint *p [[buffer(5)]],
                                        threadgroup float *gates [[threadgroup(0)]],
                                        uint3 tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint batch = p[2];
    const uint x_ld = p[3];
    const uint hidden = p[4];
    const uint wide = p[5];
    const uint hc = p[6];
    const uint h0 = tgid.x * 16u;
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 16u;
    auto at = tensor(x + ulong(m0) * x_ld, dextents<int, 2>{int(cols), 16},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + ulong(n0) * cols, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto a0 = at.slice<32, 16>(0, 0);
    auto b0 = bt.slice<32, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k0 = 0u; k0 < cols; k0 += 32u) {
        auto a = at.slice<32, 16>(int(k0), 0);
        auto b = bt.slice<32, 64>(int(k0), 0);
        op.run(a, b, acc);
    }
    for (uint i = tid; i < 16u * 64u; i += 64u) {
        gates[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint row = uint(ids[1]);
        const uint col = uint(ids[0]);
        gates[row * 64u + col] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16u * 16u; i += 64u) {
        const uint row = i >> 4u;
        const uint rem = i & 15u;
        const uint m = m0 + row;
        if (m >= batch) continue;
        const uint h = h0 + rem;
        float sum = 0.0f;
        for (uint copy = 0u; copy < hc; ++copy) {
            const float up = gates[row * 64u + copy * 16u + rem];
            const float gate = 1.0f / (1.0f + exp(-up));
            sum = fma(gate, normed[m * wide + copy * hidden + h], sum);
        }
        const float value = sum * (1.0f / float(hc));
        mixed[m * hidden + h] = value;
        mixed_half[m * hidden + h] = half(value);
    }
}



// 64x64 half tile with M on the fast grid axis so weight tiles stay shared.
kernel void gemm_q4_half_direct64_mn(device half *x [[buffer(0)]],
                                     device half *w [[buffer(1)]],
                                     device float *y [[buffer(2)]],
                                     constant uint &cols [[buffer(3)]],
                                     constant uint &rows [[buffer(4)]],
                                     constant uint &batch [[buffer(5)]],
                                     constant uint &ld [[buffer(6)]],
                                     constant uint &x_ld [[buffer(7)]],
                                     constant uint &kspan [[buffer(8)]],
                                     constant uint &kstride [[buffer(9)]],
                                     uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint m0 = tgid.x * 64u;
    const uint n0 = tgid.y * 64u;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    auto at = tensor(x + ulong(m0) * x_ld, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + ulong(n0) * cols, dextents<int, 2>{int(cols), 64},
                     array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a_first = at.slice<64, 64>(0, 0);
    auto b_first = bt.slice<64, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k0 = begin; k0 < finish; k0 += 64u) {
        auto a = at.slice<64, 64>(int(k0), 0);
        auto b = bt.slice<64, 64>(int(k0), 0);
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[ulong(tgid.z) * kstride + m * ld + n] = acc[i];
        }
    }
    (void)rows;
}

// 32x32 half tile with N on the fast grid axis (A reuse).
kernel void gemm_q4_half_direct32_nm(device half *x [[buffer(0)]],
                                     device half *w [[buffer(1)]],
                                     device float *y [[buffer(2)]],
                                     constant uint &cols [[buffer(3)]],
                                     constant uint &rows [[buffer(4)]],
                                     constant uint &batch [[buffer(5)]],
                                     constant uint &ld [[buffer(6)]],
                                     constant uint &x_ld [[buffer(7)]],
                                     constant uint &kspan [[buffer(8)]],
                                     constant uint &kstride [[buffer(9)]],
                                     uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    const uint span = kspan == 0u ? cols : kspan;
    const uint begin = tgid.z * span;
    const uint finish = min(cols, begin + span);
    auto at = tensor(x + ulong(m0) * x_ld, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(x_ld)});
    auto bt = tensor(w + ulong(n0) * cols, dextents<int, 2>{int(cols), 32},
                     array<int, 2>{1, int(cols)});
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a_first = at.slice<32, 32>(0, 0);
    auto b_first = bt.slice<32, 32>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k0 = begin; k0 < finish; k0 += 32u) {
        auto a = at.slice<32, 32>(int(k0), 0);
        auto b = bt.slice<32, 32>(int(k0), 0);
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint m = m0 + uint(ids[1]);
        const uint n = n0 + uint(ids[0]);
        if (m < batch && n < ld) {
            y[ulong(tgid.z) * kstride + ulong(m) * ld + n] = acc[i];
        }
    }
    (void)rows;
}
