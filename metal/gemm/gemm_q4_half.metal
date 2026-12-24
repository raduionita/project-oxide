// Half-staged 4-bit MoE prefill: routes are grouped into 32-row expert tiles and
// each simdgroup decodes 32 output columns into a shared half stage for MPP.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float bf16_value(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// Four 4-bit codes at `shift` as f32, built through half mantissas.
inline uint4 load_half4(device const half *x, ulong off) {
    return *reinterpret_cast<device const uint4 *>(x + off);
}

inline uint4 load_half4(device half *x, ulong off) {
    return *reinterpret_cast<device uint4 *>(x + off);
}

inline uint4 load_half4(device coherent(device) const half *x, ulong off) {
    return *reinterpret_cast<device coherent(device) const uint4 *>(x + off);
}

inline uint4 load_half4(device coherent(device) half *x, ulong off) {
    return *reinterpret_cast<device coherent(device) uint4 *>(x + off);
}

inline float4 q4f_quad(uint w, uint shift) {
    const uint bits = w >> shift;
    const uint p0 = (bits & 0xFu) | ((bits & 0xF0u) << 12u);
    const uint p1 = ((bits >> 8u) & 0xFu) | (((bits >> 8u) & 0xF0u) << 12u);
    const half2 c0 = as_type<half2>(p0 | 0x64006400u) - half2(1024.0h);
    const half2 c1 = as_type<half2>(p1 | 0x64006400u) - half2(1024.0h);
    return float4(float2(c0), float2(c1));
}

// Copies each routed assignment row from its chunk row into the padded layout.
// One threadgroup handles one chunk row, reading each source uint4 once.
// p = [cols, top_k, rows]
kernel void moe_gather_half(device const half *src [[buffer(0)]],
                            device const uint *slot [[buffer(1)]],
                            device half *dst [[buffer(2)]],
                            const constant uint *p [[buffer(3)]],
                            uint tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint top_k = p[1];
    const uint rows = p[2];
    const uint words = cols >> 3u;
    const uint row = tgid >> 1u;
    const uint part = tgid & 1u;
    if (row >= rows) {
        return;
    }
    device const uint4 *s = reinterpret_cast<device const uint4 *>(src);
    device uint4 *d = reinterpret_cast<device uint4 *>(dst);
    const uint base = row * words;
    const uint slots = row * top_k;
    for (uint w = tid; w < words; w += 256u) {
        const uint4 v = s[base + w];
        for (uint j = part; j < top_k; j += 2u) {
            const uint wide = slot[slots + j];
            d[ulong(wide) * words + w] = v;
        }
    }
}

// Raw one-step payload for one weight row; loaded ahead of the MPP step.
struct Q4Raw {
    uint4 w;
    ushort s;
    ushort b;
};

inline Q4Raw load_q4_raw(device const uint *wrow, device const ushort *srow,
                         device const ushort *brow, uint step) {
    Q4Raw r;
    r.w = *reinterpret_cast<device const uint4 *>(wrow + step * 4u);
    r.s = srow[step >> 1u];
    r.b = brow[step >> 1u];
    return r;
}

inline uint4 load_q4_words(device const uint *wrow, uint step) {
    return *reinterpret_cast<device const uint4 *>(wrow + step * 4u);
}

inline void dequant_q4_raw(Q4Raw raw, threadgroup half *dst) {
    const half sc = half(bf16_value(raw.s));
    const half bi = half(bf16_value(raw.b));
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


// One lane sums one output column over K for 1 or 2 live rows directly from raw weights.
template <uint R>
inline void moe_col_lane_run(device const uint *packed, device const ushort *scales,
                             device const ushort *biases, device const half *x,
                             constant uint *p, uint expert, uint live, uint start,
                             uint col, float (&sums)[R]) {
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint wrow = expert * outcols + col;
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    const uint steps = input_cols >> 5u;
    device const uint *wp = packed + ulong(wrow) * words;
    device const ushort *sp = scales + ulong(wrow) * groups;
    device const ushort *bp = biases + ulong(wrow) * groups;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) sums[r] = 0.0f;
    for (uint t = 0u; t < steps; ++t) {
        const uint4 w = *reinterpret_cast<device const uint4 *>(wp + t * 4u);
        const uint grp = t >> 1u;
        const half sc = half(bf16_value(sp[grp]));
        const half bi = half(bf16_value(bp[grp]));
        const half2 sc2 = half2(sc);
        const half2 bi2 = half2(bi);
        const uint ws[4] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint ww = ws[wi];
            const uint p0 = (ww & 0xFu) | ((ww & 0xF0u) << 12u);
            const uint p1 = ((ww >> 8u) & 0xFu) | (((ww >> 8u) & 0xF0u) << 12u);
            const uint p2 = ((ww >> 16u) & 0xFu) | (((ww >> 16u) & 0xF0u) << 12u);
            const uint p3 = ((ww >> 24u) & 0xFu) | (((ww >> 24u) & 0xF0u) << 12u);
            const half2 o0 = fma(as_type<half2>(p0 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 o1 = fma(as_type<half2>(p1 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 o2 = fma(as_type<half2>(p2 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 o3 = fma(as_type<half2>(p3 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const float2 w0 = float2(o0);
            const float2 w1 = float2(o1);
            const float2 w2 = float2(o2);
            const float2 w3 = float2(o3);
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= live) break;
                const uint xoff = (start + r) * input_cols + t * 32u + wi * 8u;
                const uint4 xv = *reinterpret_cast<device const uint4 *>(x + xoff);
                const float2 x0 = float2(as_type<half2>(xv.x));
                const float2 x1 = float2(as_type<half2>(xv.y));
                const float2 x2 = float2(as_type<half2>(xv.z));
                const float2 x3 = float2(as_type<half2>(xv.w));
                sums[r] += w0.x * x0.x + w0.y * x0.y + w1.x * x1.x + w1.y * x1.y
                         + w2.x * x2.x + w2.y * x2.y + w3.x * x3.x + w3.y * x3.y;
            }
        }
    }
}

// One lane sums one output column over K for 1 or 2 live rows directly from raw weights.
template <uint R, typename X>
inline void moe_chain_col_lane_run(device const uint *packed, device const ushort *scales,
                             device const ushort *biases, X x,
                             uint input_cols, uint outcols, uint expert, uint live, uint start,
                             uint col, float (&sums)[R]) {
    const uint wrow = expert * outcols + col;
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    const uint steps = input_cols >> 5u;
    device const uint *wp = packed + ulong(wrow) * words;
    device const ushort *sp = scales + ulong(wrow) * groups;
    device const ushort *bp = biases + ulong(wrow) * groups;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) sums[r] = 0.0f;
    for (uint t = 0u; t < steps; ++t) {
        const uint4 w = *reinterpret_cast<device const uint4 *>(wp + t * 4u);
        const uint grp = t >> 1u;
        const half sc = half(bf16_value(sp[grp]));
        const half bi = half(bf16_value(bp[grp]));
        const half2 sc2 = half2(sc);
        const half2 bi2 = half2(bi);
        const uint ws[4] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint ww = ws[wi];
            const uint p0 = (ww & 0xFu) | ((ww & 0xF0u) << 12u);
            const uint p1 = ((ww >> 8u) & 0xFu) | (((ww >> 8u) & 0xF0u) << 12u);
            const uint p2 = ((ww >> 16u) & 0xFu) | (((ww >> 16u) & 0xF0u) << 12u);
            const uint p3 = ((ww >> 24u) & 0xFu) | (((ww >> 24u) & 0xF0u) << 12u);
            const half2 o0 = fma(as_type<half2>(p0 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 o1 = fma(as_type<half2>(p1 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 o2 = fma(as_type<half2>(p2 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 o3 = fma(as_type<half2>(p3 | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const float2 w0 = float2(o0);
            const float2 w1 = float2(o1);
            const float2 w2 = float2(o2);
            const float2 w3 = float2(o3);
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= live) break;
                const uint xoff = (start + r) * input_cols + t * 32u + wi * 8u;
                const uint4 xv = load_half4(x, ulong(xoff));
                const float2 x0 = float2(as_type<half2>(xv.x));
                const float2 x1 = float2(as_type<half2>(xv.y));
                const float2 x2 = float2(as_type<half2>(xv.z));
                const float2 x3 = float2(as_type<half2>(xv.w));
                sums[r] += w0.x * x0.x + w0.y * x0.y + w1.x * x1.x + w1.y * x1.y
                         + w2.x * x2.x + w2.y * x2.y + w3.x * x3.x + w3.y * x3.y;
            }
        }
    }
}

// Runs one M-row, 32-column gate or up slice on a simdgroup's half stage.
template <uint R>
inline void moe_gate_up_run(device const uint *packed, device const ushort *scales,
                            device const ushort *biases, device half *x,
                            device const float *pw, device half *act,
                            constant uint *p, uint expert, uint row0, uint live,
                            uint start, uint n0, uint sg, uint lane,
                            threadgroup half *mystage, threadgroup float *gate_buf) {
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint is_up = sg;
    const uint wrow = expert * outcols + n0 + lane;
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    const uint steps = input_cols >> 5u;
    device const uint *wp = packed + ulong(wrow) * words;
    device const ushort *sp = scales + ulong(wrow) * groups;
    device const ushort *bp = biases + ulong(wrow) * groups;

    Q4Raw raw;
    raw.w = load_q4_words(wp, 0u);
    raw.s = sp[0];
    raw.b = bp[0];
    dequant_q4_raw(raw, mystage + lane * 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(R, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto at = tensor(x + ulong(start) * input_cols,
                     dextents<int, 2>{int(input_cols), int(R)},
                     array<int, 2>{1, int(input_cols)});
    auto a_first = at.slice<32, int(R)>(0, 0);
    auto bt_first = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage, dextents<int, 2>{32, 32},
                           array<int, 2>{1, 32}).slice<32, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        Q4Raw next = raw;
        if (t + 1u < steps) {
            const uint ns = t + 1u;
            next.w = load_q4_words(wp, ns);
            if ((ns & 1u) == 0u) {
                next.s = sp[ns >> 1u];
                next.b = bp[ns >> 1u];
            }
        }
        auto a0 = at.slice<32, int(R)>(int(t * 32u), 0);
        auto bt = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage + buf * (32u * 32u), dextents<int, 2>{32, 32},
                         array<int, 2>{1, 32});
        auto b0 = bt.slice<32, 32>(0, 0);
        op.run(a0, b0, acc);
        if (t + 1u < steps) {
            dequant_q4_raw(next, mystage + (buf ^ 1u) * (32u * 32u) + lane * 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        raw = next;
    }
    threadgroup float *up_buf = gate_buf + 1024u;
    threadgroup float *mine = is_up ? up_buf : gate_buf;
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint row = uint(ids[1]);
        if (row < live) {
            mine[row * 32u + uint(ids[0])] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32u + lane;
    const uint total = live * 32u;
    for (uint at = tid; at < total; at += 64u) {
        const uint row = at >> 5u;
        const uint col = at & 31u;
        const uint prow = start + row;
        const float g = gate_buf[row * 32u + col];
        const float up = up_buf[row * 32u + col];
        const float value = (g / (1.0f + exp(-g))) * up * pw[prow];
        act[prow * outcols + n0 + col] = half(value);
    }
}

template <uint R>
inline void moe_down_run(device const uint *packed, device const ushort *scales,
                         device const ushort *biases, device half *x,
                         device float *out, constant uint *p, uint expert,
                         uint live, uint start, uint n0, uint lane,
                         threadgroup half *mystage) {
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint wrow = expert * outcols + n0 + lane;
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    const uint steps = input_cols >> 5u;
    device const uint *wp = packed + ulong(wrow) * words;
    device const ushort *sp = scales + ulong(wrow) * groups;
    device const ushort *bp = biases + ulong(wrow) * groups;

    Q4Raw raw;
    raw.w = load_q4_words(wp, 0u);
    raw.s = sp[0];
    raw.b = bp[0];
    dequant_q4_raw(raw, mystage + lane * 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(R, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto at = tensor(x + ulong(start) * input_cols,
                     dextents<int, 2>{int(input_cols), int(R)},
                     array<int, 2>{1, int(input_cols)});
    auto a_first = at.slice<32, int(R)>(0, 0);
    auto bt_first = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage, dextents<int, 2>{32, 32},
                           array<int, 2>{1, 32}).slice<32, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        Q4Raw next = raw;
        if (t + 1u < steps) {
            const uint ns = t + 1u;
            next.w = load_q4_words(wp, ns);
            if ((ns & 1u) == 0u) {
                next.s = sp[ns >> 1u];
                next.b = bp[ns >> 1u];
            }
        }
        auto a0 = at.slice<32, int(R)>(int(t * 32u), 0);
        auto bt = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage + buf * (32u * 32u), dextents<int, 2>{32, 32},
                         array<int, 2>{1, 32});
        auto b0 = bt.slice<32, 32>(0, 0);
        op.run(a0, b0, acc);
        if (t + 1u < steps) {
            dequant_q4_raw(next, mystage + (buf ^ 1u) * (32u * 32u) + lane * 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        raw = next;
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint row = uint(ids[1]);
        if (row < live) {
            const uint prow = start + row;
            const uint col = n0 + uint(ids[0]);
            out[ulong(prow) * outcols + col] = acc[i];
        }
    }
}

// Runs one M-row, 32-column gate or up slice on a simdgroup's half stage.
template <uint R, typename Act>
inline void moe_chain_gate_up_run(device const uint *packed, device const ushort *scales,
                            device const ushort *biases, device half *x,
                            device const float *pw, Act act,
                            uint input_cols, uint outcols, uint expert, uint row0, uint live,
                            uint start, uint n0, uint sg, uint lane,
                            threadgroup half *mystage, threadgroup float *gate_buf) {
    const uint is_up = sg;
    const uint wrow = expert * outcols + n0 + lane;
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    const uint steps = input_cols >> 5u;
    device const uint *wp = packed + ulong(wrow) * words;
    device const ushort *sp = scales + ulong(wrow) * groups;
    device const ushort *bp = biases + ulong(wrow) * groups;

    Q4Raw raw;
    raw.w = load_q4_words(wp, 0u);
    raw.s = sp[0];
    raw.b = bp[0];
    dequant_q4_raw(raw, mystage + lane * 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(R, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto at = tensor(x + ulong(start) * input_cols,
                     dextents<int, 2>{int(input_cols), int(R)},
                     array<int, 2>{1, int(input_cols)});
    auto a_first = at.slice<32, int(R)>(0, 0);
    auto bt_first = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage, dextents<int, 2>{32, 32},
                           array<int, 2>{1, 32}).slice<32, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        Q4Raw next = raw;
        if (t + 1u < steps) {
            const uint ns = t + 1u;
            next.w = load_q4_words(wp, ns);
            if ((ns & 1u) == 0u) {
                next.s = sp[ns >> 1u];
                next.b = bp[ns >> 1u];
            }
        }
        auto a0 = at.slice<32, int(R)>(int(t * 32u), 0);
        auto bt = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage + buf * (32u * 32u), dextents<int, 2>{32, 32},
                         array<int, 2>{1, 32});
        auto b0 = bt.slice<32, 32>(0, 0);
        op.run(a0, b0, acc);
        if (t + 1u < steps) {
            dequant_q4_raw(next, mystage + (buf ^ 1u) * (32u * 32u) + lane * 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        raw = next;
    }
    threadgroup float *up_buf = gate_buf + 1024u;
    threadgroup float *mine = is_up ? up_buf : gate_buf;
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint row = uint(ids[1]);
        if (row < live) {
            mine[row * 32u + uint(ids[0])] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32u + lane;
    const uint total = live * 32u;
    for (uint at = tid; at < total; at += 64u) {
        const uint row = at >> 5u;
        const uint col = at & 31u;
        const uint prow = start + row;
        const float g = gate_buf[row * 32u + col];
        const float up = up_buf[row * 32u + col];
        const float value = (g / (1.0f + exp(-g))) * up * pw[prow];
        act[prow * outcols + n0 + col] = half(value);
    }
}

// Fused gate/up MoE prefill tile: one threadgroup per (tile, 32 output columns),
// two simdgroups compute gate and up, the up side applies SiLU(gate) * pw.
// Bindings: gate w/s/b, up w/s/b, x half, padded, tiles, pw, act half, counts, p.
kernel void moe_q4_gate_up(device const uint *gate_packed [[buffer(0)]],
                           device const ushort *gate_scales [[buffer(1)]],
                           device const ushort *gate_biases [[buffer(2)]],
                           device const uint *up_packed [[buffer(3)]],
                           device const ushort *up_scales [[buffer(4)]],
                           device const ushort *up_biases [[buffer(5)]],
                           device half *x [[buffer(6)]],
                           device const uint *padded [[buffer(7)]],
                           device const uint *tiles [[buffer(8)]],
                           device const float *pw [[buffer(9)]],
                           device half *act [[buffer(10)]],
                           device const uint *counts [[buffer(11)]],
                           constant uint *p [[buffer(12)]],
                           threadgroup half *stage [[threadgroup(0)]],
                           uint flat [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) {
        return;
    }
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint n0 = col_tile * 32u;
    const bool is_up = sg == 1u;
    device const uint *packed = is_up ? up_packed : gate_packed;
    device const ushort *scales = is_up ? up_scales : gate_scales;
    device const ushort *biases = is_up ? up_biases : gate_biases;
    threadgroup half *mystage = stage + sg * (2u * 32u * 32u);
    // The gate stage is idle after its K loop and holds the 32x32 f32 gates.
    threadgroup float *gate_buf = reinterpret_cast<threadgroup float *>(stage);
    if (live <= 2u && p[5] != 0u) {
        threadgroup float *mine = reinterpret_cast<threadgroup float *>(mystage);
        if (live == 1u) {
            float sums1[1];
            moe_col_lane_run<1>(packed, scales, biases, x, p, expert, 1u, start, n0 + lane, sums1);
            mine[lane] = sums1[0];
        } else {
            float sums2[2];
            moe_col_lane_run<2>(packed, scales, biases, x, p, expert, 2u, start, n0 + lane, sums2);
            mine[lane] = sums2[0];
            mine[32u + lane] = sums2[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *gbuf = reinterpret_cast<threadgroup float *>(stage);
        threadgroup float *ubuf = reinterpret_cast<threadgroup float *>(stage + 2u * 32u * 32u);
        const uint tid = sg * 32u + lane;
        if (tid < live * 32u) {
            const uint row = tid >> 5u;
            const uint col = tid & 31u;
            const float g = gbuf[row * 32u + col];
            const float u = ubuf[row * 32u + col];
            const uint prow = start + row;
            const float value = (g / (1.0f + exp(-g))) * u * pw[prow];
            act[ulong(prow) * p[1] + n0 + col] = half(value);
        }
        return;
    }
    if (live <= 8u) {
        moe_gate_up_run<8>(packed, scales, biases, x, pw, act, p, expert, row0, live,
                           start, n0, sg, lane, mystage, gate_buf);
    } else if (live <= 16u) {
        moe_gate_up_run<16>(packed, scales, biases, x, pw, act, p, expert, row0, live,
                            start, n0, sg, lane, mystage, gate_buf);
    } else if (live <= 24u) {
        moe_gate_up_run<24>(packed, scales, biases, x, pw, act, p, expert, row0, live,
                            start, n0, sg, lane, mystage, gate_buf);
    } else {
        moe_gate_up_run<32>(packed, scales, biases, x, pw, act, p, expert, row0, live,
                            start, n0, sg, lane, mystage, gate_buf);
    }
}

// Down MoE prefill tile: two simdgroups cover 64 output columns.
kernel void moe_q4_down(device const uint *packed [[buffer(0)]],
                        device const ushort *scales [[buffer(1)]],
                        device const ushort *biases [[buffer(2)]],
                        device half *x [[buffer(3)]],
                        device const uint *padded [[buffer(4)]],
                        device const uint *tiles [[buffer(5)]],
                        device const uint *counts [[buffer(6)]],
                        device float *out [[buffer(7)]],
                        constant uint *p [[buffer(8)]],
                        threadgroup half *stage [[threadgroup(0)]],
                        uint flat [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) {
        return;
    }
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint n0 = col_tile * 64u + sg * 32u;
    threadgroup half *mystage = stage + sg * (2u * 32u * 32u);
    if (live <= 2u && p[5] != 0u) {
        if (live == 1u) {
            float sums1[1];
            moe_col_lane_run<1>(packed, scales, biases, x, p, expert, 1u, start, n0 + lane, sums1);
            out[ulong(start) * p[1] + n0 + lane] = sums1[0];
        } else {
            float sums2[2];
            moe_col_lane_run<2>(packed, scales, biases, x, p, expert, 2u, start, n0 + lane, sums2);
            out[ulong(start) * p[1] + n0 + lane] = sums2[0];
            out[ulong(start + 1u) * p[1] + n0 + lane] = sums2[1];
        }
        return;
    }
    if (live <= 8u) {
        moe_down_run<8>(packed, scales, biases, x, out, p, expert, live, start, n0, lane, mystage);
    } else if (live <= 16u) {
        moe_down_run<16>(packed, scales, biases, x, out, p, expert, live, start, n0, lane, mystage);
    } else if (live <= 24u) {
        moe_down_run<24>(packed, scales, biases, x, out, p, expert, live, start, n0, lane, mystage);
    } else {
        moe_down_run<32>(packed, scales, biases, x, out, p, expert, live, start, n0, lane, mystage);
    }
}

// Stages coherent activation rows and runs one down slice on a simdgroup stage.
template <uint R>
inline void moe_down_coherent_run(device const uint *packed, device const ushort *scales,
                                  device const ushort *biases,
                                  device coherent(device) half *x, device float *out,
                                  uint input_cols, uint outcols, uint expert,
                                  uint live, uint start, uint n0, uint lane,
                                  threadgroup half *mystage) {
    const uint wrow = expert * outcols + n0 + lane;
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    const uint steps = input_cols >> 5u;
    device const uint *wp = packed + ulong(wrow) * words;
    device const ushort *sp = scales + ulong(wrow) * groups;
    device const ushort *bp = biases + ulong(wrow) * groups;
    constexpr auto desc = matmul2d_descriptor(R, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    threadgroup half *left_stage = mystage + 1024u;
    auto left = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(left_stage, dextents<int, 2>{32, int(R)},
                       array<int, 2>{1, 32}).slice<32, int(R)>(0, 0);
    auto bt_first = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage, dextents<int, 2>{32, 32},
                           array<int, 2>{1, 32}).slice<32, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(left), decltype(bt_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    Q4Raw raw;
    raw.w = load_q4_words(wp, 0u);
    raw.s = sp[0];
    raw.b = bp[0];
    threadgroup uint4 *left_words = reinterpret_cast<threadgroup uint4 *>(left_stage);
    const uint col = lane & 3u;
    for (uint t = 0u; t < steps; ++t) {
        // Copy this step's coherent rows and zero the padded tail.
        #pragma unroll
        for (uint row = lane >> 2u; row < R; row += 8u) {
            uint4 v = uint4(0u);
            if (row < live) {
                device coherent(device) const half *src =
                    x + ulong(start + row) * input_cols + ulong(t) * 32u;
                v = *reinterpret_cast<device coherent(device) const uint4 *>(src + col * 8u);
            }
            left_words[row * 4u + col] = v;
        }
        dequant_q4_raw(raw, mystage + lane * 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        Q4Raw next = raw;
        if (t + 1u < steps) {
            const uint ns = t + 1u;
            next.w = load_q4_words(wp, ns);
            if ((ns & 1u) == 0u) {
                next.s = sp[ns >> 1u];
                next.b = bp[ns >> 1u];
            }
        }
        auto b0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage, dextents<int, 2>{32, 32},
                         array<int, 2>{1, 32}).slice<32, 32>(0, 0);
        op.run(left, b0, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        raw = next;
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint row = uint(ids[1]);
        if (row < live) {
            out[ulong(start + row) * outcols + n0 + uint(ids[0])] = acc[i];
        }
    }
}

// Runs one down tile, keeping the short-row column path for exact parity.
inline void moe_chain_down_tile(device const uint *packed, device const ushort *scales,
                                device const ushort *biases, device coherent(device) half *act,
                                device float *out, uint inter, uint hidden,
                                uint expert, uint live, uint start, uint n0,
                                uint sg, uint lane, threadgroup half *mystage,
                                bool col_enabled) {
    if (live <= 2u && col_enabled) {
        if (live == 1u) {
            float sums1[1];
            moe_chain_col_lane_run<1>(packed, scales, biases, act, inter, hidden, expert,
                                1u, start, n0 + lane, sums1);
            out[ulong(start) * hidden + n0 + lane] = sums1[0];
        } else {
            float sums2[2];
            moe_chain_col_lane_run<2>(packed, scales, biases, act, inter, hidden, expert,
                                2u, start, n0 + lane, sums2);
            out[ulong(start) * hidden + n0 + lane] = sums2[0];
            out[ulong(start + 1u) * hidden + n0 + lane] = sums2[1];
        }
        return;
    }
    if (live <= 8u) {
        moe_down_coherent_run<8>(packed, scales, biases, act, out, inter, hidden,
                                 expert, live, start, n0, lane, mystage);
    } else {
        moe_down_coherent_run<16>(packed, scales, biases, act, out, inter, hidden,
                                  expert, live, start, n0, lane, mystage);
    }
}

inline bool moe_chain_arrive_last(device atomic_uint *counter, uint splits, uint tid,
                                  threadgroup uint *arrival) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        *arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed) + 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*arrival != splits) {
        return false;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return true;
}

// Chained gate/up and down pass over the grouped expert tiles.
// p = [hidden, inter, experts, pad, gate_tiles, down_tiles, col_enabled]
kernel void moe_q4_chain(device const uint *gate_packed [[buffer(0)]],
                         device const ushort *gate_scales [[buffer(1)]],
                         device const ushort *gate_biases [[buffer(2)]],
                         device const uint *up_packed [[buffer(3)]],
                         device const ushort *up_scales [[buffer(4)]],
                         device const ushort *up_biases [[buffer(5)]],
                         device const uint *down_packed [[buffer(6)]],
                         device const ushort *down_scales [[buffer(7)]],
                         device const ushort *down_biases [[buffer(8)]],
                         device half *x [[buffer(9)]],
                         device const uint *padded [[buffer(10)]],
                         device const uint *tiles [[buffer(11)]],
                         device const float *pw [[buffer(12)]],
                         device coherent(device) half *act [[buffer(13)]],
                         device const uint *counts [[buffer(14)]],
                         device float *out [[buffer(15)]],
                         device uint *chain [[buffer(16)]],
                         constant uint *p [[buffer(17)]],
                         device const uint *args [[buffer(18)]],
                         threadgroup half *stage [[threadgroup(0)]],
                         uint flat [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    const uint hidden = p[0];
    const uint inter = p[1];
    const uint experts = p[2];
    const uint pad = p[3];
    const uint gate_tiles = p[4];
    const uint down_tiles = p[5];
    const bool col_enabled = p[6] != 0u;
    const uint total = args[11];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint stride = down_tiles + 1u;
    const uint gate_total = total * gate_tiles;
    threadgroup half *mystage = stage + sg * (2u * 32u * 32u);
    if (flat < gate_total) {
        const uint tile_idx = flat / gate_tiles;
        const uint col_tile = flat - tile_idx * gate_tiles;
        const uint tile = tiles[tile_idx];
        const uint expert = tile & 255u;
        const uint row0 = tile >> 8u;
        const uint count = counts[expert];
        if (expert >= experts || row0 >= count) {
            return;
        }
        const uint live = min(pad, count - row0);
        const uint start = padded[expert] + row0;
        const uint n0 = col_tile * 32u;
        const bool is_up = sg == 1u;
        device const uint *packed = is_up ? up_packed : gate_packed;
        device const ushort *scales = is_up ? up_scales : gate_scales;
        device const ushort *biases = is_up ? up_biases : gate_biases;
        threadgroup float *gate_buf = reinterpret_cast<threadgroup float *>(stage);
        if (live <= 2u && col_enabled && row0 == 0u) {
            threadgroup float *mine = reinterpret_cast<threadgroup float *>(mystage);
            if (live == 1u) {
                float sums1[1];
                moe_chain_col_lane_run<1>(packed, scales, biases, x, hidden, inter, expert,
                                    1u, start, n0 + lane, sums1);
                mine[lane] = sums1[0];
            } else {
                float sums2[2];
                moe_chain_col_lane_run<2>(packed, scales, biases, x, hidden, inter, expert,
                                    2u, start, n0 + lane, sums2);
                mine[lane] = sums2[0];
                mine[32u + lane] = sums2[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *gbuf = reinterpret_cast<threadgroup float *>(stage);
            threadgroup float *ubuf = reinterpret_cast<threadgroup float *>(stage + 2u * 32u * 32u);
            if (tid < live * 32u) {
                const uint row = tid >> 5u;
                const uint col = tid & 31u;
                const float g = gbuf[row * 32u + col];
                const float u = ubuf[row * 32u + col];
                const uint prow = start + row;
                const float value = (g / (1.0f + exp(-g))) * u * pw[prow];
                act[ulong(prow) * inter + n0 + col] = half(value);
            }
        } else if (live <= 8u) {
            moe_chain_gate_up_run<8, device coherent(device) half *>(
                packed, scales, biases, x, pw, act, hidden, inter, expert, row0, live,
                start, n0, sg, lane, mystage, gate_buf);
        } else {
            moe_chain_gate_up_run<16, device coherent(device) half *>(
                packed, scales, biases, x, pw, act, hidden, inter, expert, row0, live,
                start, n0, sg, lane, mystage, gate_buf);
        }
        device atomic_uint *counter =
            reinterpret_cast<device atomic_uint *>(chain + ulong(tile_idx) * stride);
        threadgroup uint arrival_slot;
        const bool last = moe_chain_arrive_last(counter, gate_tiles, tid, &arrival_slot);
        if (!last) {
            return;
        }
        threadgroup uint mark_state[64];
        if (tid < down_tiles) {
            mark_state[tid] = atomic_exchange_explicit(counter + 1u + tid, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint xi = 0u; xi < down_tiles; ++xi) {
            if (mark_state[xi] == 2u) {
                const uint n0d = xi * 64u + sg * 32u;
                moe_chain_down_tile(down_packed, down_scales, down_biases, act, out,
                                    inter, hidden, expert, live, start, n0d, sg, lane,
                                    mystage, col_enabled && row0 == 0u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }
    const uint j = flat - gate_total;
    const uint tile_idx = j / down_tiles;
    const uint col_tile = j - tile_idx * down_tiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) {
        return;
    }
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    device atomic_uint *counter =
        reinterpret_cast<device atomic_uint *>(chain + ulong(tile_idx) * stride);
    threadgroup uint ready_slot;
    if (tid == 0u) {
        device atomic_uint *mark = counter + 1u + col_tile;
        bool ready = false;
        for (uint poll = 0u; poll < 65536u; ++poll) {
            if (atomic_load_explicit(mark, memory_order_relaxed) == 1u) {
                ready = true;
                break;
            }
        }
        if (!ready) {
            const uint old = atomic_exchange_explicit(mark, 2u, memory_order_relaxed);
            ready = old == 1u;
        }
        ready_slot = ready ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ready_slot == 0u) {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint n0 = col_tile * 64u + sg * 32u;
    moe_chain_down_tile(down_packed, down_scales, down_biases, act, out,
                        inter, hidden, expert, live, start, n0, sg, lane,
                        mystage, col_enabled && row0 == 0u);
}

// Warp-per-column MoE tiles for short verify blocks: each lane reads one
// 32-value weight block of the same output column, then the warp sums rows.
template <uint R>
inline void moe_col_gate_up_run(device const uint *gate_packed,
                                device const ushort *gate_scales,
                                device const ushort *gate_biases,
                                device const uint *up_packed,
                                device const ushort *up_scales,
                                device const ushort *up_biases,
                                device half *x, device const float *pw,
                                device half *act, constant uint *p,
                                uint expert, uint live, uint start, uint n0,
                                uint lane) {
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint wrow = expert * outcols + n0;
    const uint words = input_cols >> 3u;
    const uint nblocks = words >> 2u;
    const uint groups = input_cols >> 6u;
    device const uint4 *gp = reinterpret_cast<device const uint4 *>(
        gate_packed + ulong(wrow) * words);
    device const uint4 *up = reinterpret_cast<device const uint4 *>(
        up_packed + ulong(wrow) * words);
    device const ushort *gscales = gate_scales + ulong(wrow) * groups;
    device const ushort *gbiases = gate_biases + ulong(wrow) * groups;
    device const ushort *uscales = up_scales + ulong(wrow) * groups;
    device const ushort *ubiases = up_biases + ulong(wrow) * groups;
    float gsum[R];
    float usum[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        gsum[r] = 0.0f;
        usum[r] = 0.0f;
    }
    if (lane < nblocks) {
    uint4 gw = gp[lane];
    uint4 uw = up[lane];
    uint grp = lane >> 1u;
    ushort gsc_bits = gscales[grp];
    ushort gbi_bits = gbiases[grp];
    ushort usc_bits = uscales[grp];
    ushort ubi_bits = ubiases[grp];
    for (uint b = lane; b < nblocks; b += 32u) {
        uint4 next_gw = gw;
        uint4 next_uw = uw;
        ushort ngsc = gsc_bits, ngbi = gbi_bits, nusc = usc_bits, nubi = ubi_bits;
        if (b + 32u < nblocks) {
            next_gw = gp[b + 32u];
            next_uw = up[b + 32u];
            const uint ng = (b + 32u) >> 1u;
            ngsc = gscales[ng];
            ngbi = gbiases[ng];
            nusc = uscales[ng];
            nubi = ubiases[ng];
        }
        const uint4 gw_cur = gw;
        const uint4 uw_cur = uw;
        const half gsc = half(bf16_value(gsc_bits));
        const half gbi = half(bf16_value(gbi_bits));
        const half usc = half(bf16_value(usc_bits));
        const half ubi = half(bf16_value(ubi_bits));
        gw = next_gw; uw = next_uw;
        gsc_bits = ngsc; gbi_bits = ngbi; usc_bits = nusc; ubi_bits = nubi;
        const uint4 gwv = gw_cur;
        const uint4 uwv = uw_cur;
        const half2 gsc2 = half2(gsc);
        const half2 gbi2 = half2(gbi);
        const half2 usc2 = half2(usc);
        const half2 ubi2 = half2(ubi);
        const uint gws[4] = {gwv.x, gwv.y, gwv.z, gwv.w};
        const uint uws[4] = {uwv.x, uwv.y, uwv.z, uwv.w};
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint wg = gws[wi];
            const uint pg0 = (wg & 0xFu) | ((wg & 0xF0u) << 12u);
            const uint pg1 = ((wg >> 8u) & 0xFu) | (((wg >> 8u) & 0xF0u) << 12u);
            const uint pg2 = ((wg >> 16u) & 0xFu) | (((wg >> 16u) & 0xF0u) << 12u);
            const uint pg3 = ((wg >> 24u) & 0xFu) | (((wg >> 24u) & 0xF0u) << 12u);
            const half2 go0 = fma(as_type<half2>(pg0 | 0x64006400u) - half2(1024.0h), gsc2, gbi2);
            const half2 go1 = fma(as_type<half2>(pg1 | 0x64006400u) - half2(1024.0h), gsc2, gbi2);
            const half2 go2 = fma(as_type<half2>(pg2 | 0x64006400u) - half2(1024.0h), gsc2, gbi2);
            const half2 go3 = fma(as_type<half2>(pg3 | 0x64006400u) - half2(1024.0h), gsc2, gbi2);
            const uint wu = uws[wi];
            const uint pu0 = (wu & 0xFu) | ((wu & 0xF0u) << 12u);
            const uint pu1 = ((wu >> 8u) & 0xFu) | (((wu >> 8u) & 0xF0u) << 12u);
            const uint pu2 = ((wu >> 16u) & 0xFu) | (((wu >> 16u) & 0xF0u) << 12u);
            const uint pu3 = ((wu >> 24u) & 0xFu) | (((wu >> 24u) & 0xF0u) << 12u);
            const half2 uo0 = fma(as_type<half2>(pu0 | 0x64006400u) - half2(1024.0h), usc2, ubi2);
            const half2 uo1 = fma(as_type<half2>(pu1 | 0x64006400u) - half2(1024.0h), usc2, ubi2);
            const half2 uo2 = fma(as_type<half2>(pu2 | 0x64006400u) - half2(1024.0h), usc2, ubi2);
            const half2 uo3 = fma(as_type<half2>(pu3 | 0x64006400u) - half2(1024.0h), usc2, ubi2);
            const uint xoff = b * 32u + wi * 8u;
            const float2 g0 = float2(go0);
            const float2 g1 = float2(go1);
            const float2 g2 = float2(go2);
            const float2 g3 = float2(go3);
            const float2 u0 = float2(uo0);
            const float2 u1 = float2(uo1);
            const float2 u2 = float2(uo2);
            const float2 u3 = float2(uo3);
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= live) break;
                device const half2 *xp = reinterpret_cast<device const half2 *>(
                    x + ulong(start + r) * input_cols + xoff);
                const float2 x0 = float2(xp[0]);
                const float2 x1 = float2(xp[1]);
                const float2 x2 = float2(xp[2]);
                const float2 x3 = float2(xp[3]);
                gsum[r] += g0.x * x0.x + g0.y * x0.y + g1.x * x1.x + g1.y * x1.y
                         + g2.x * x2.x + g2.y * x2.y + g3.x * x3.x + g3.y * x3.y;
                usum[r] += u0.x * x0.x + u0.y * x0.y + u1.x * x1.x + u1.y * x1.y
                         + u2.x * x2.x + u2.y * x2.y + u3.x * x3.x + u3.y * x3.y;
            }
        }
    }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        const float g = simd_sum(gsum[r]);
        const float u = simd_sum(usum[r]);
        if (lane == 0u) {
            const uint prow = start + r;
            const float value = (g / (1.0f + exp(-g))) * u * pw[prow];
            act[ulong(prow) * outcols + n0] = half(value);
        }
    }
}

kernel void moe_q4_gate_up_col(device const uint *gate_packed [[buffer(0)]],
                               device const ushort *gate_scales [[buffer(1)]],
                               device const ushort *gate_biases [[buffer(2)]],
                               device const uint *up_packed [[buffer(3)]],
                               device const ushort *up_scales [[buffer(4)]],
                               device const ushort *up_biases [[buffer(5)]],
                               device half *x [[buffer(6)]],
                               device const uint *padded [[buffer(7)]],
                               device const uint *tiles [[buffer(8)]],
                               device const float *pw [[buffer(9)]],
                               device half *act [[buffer(10)]],
                               device const uint *counts [[buffer(11)]],
                               constant uint *p [[buffer(12)]],
                               uint flat [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint n0 = col_tile * 8u + warp;
    if (n0 >= p[1]) return;
    if (live == 1u) {
        moe_col_gate_up_run<1>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                               up_biases, x, pw, act, p, expert, live, start, n0, lane);
    } else if (live == 2u) {
        moe_col_gate_up_run<2>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                               up_biases, x, pw, act, p, expert, live, start, n0, lane);
    } else if (live <= 4u) {
        moe_col_gate_up_run<4>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                               up_biases, x, pw, act, p, expert, live, start, n0, lane);
    } else if (live <= 8u) {
        moe_col_gate_up_run<8>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                               up_biases, x, pw, act, p, expert, live, start, n0, lane);
    } else {
        moe_col_gate_up_run<16>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                up_biases, x, pw, act, p, expert, live, start, n0, lane);
    }
}

// Shared-staged gate/up column tile: the threadgroup stages one 32-block
// slice of the live x rows once and all eight warps read it from shared.
template <uint R, bool ApplyPw = true>
inline void moe_col_gate_up_smem_run(device const uint *gate_packed,
                                     device const ushort *gate_scales,
                                     device const ushort *gate_biases,
                                     device const uint *up_packed,
                                     device const ushort *up_scales,
                                     device const ushort *up_biases,
                                     device half *x, device const float *pw,
                                     device half *act, constant uint *p,
                                     uint expert, uint live, uint start, uint n0,
                                     uint tid, threadgroup half *xs) {
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint words = input_cols >> 3u;
    const uint nblocks = words >> 2u;
    const uint groups = input_cols >> 6u;
    const uint lane = tid & 31u;
    const uint wrow = expert * outcols + n0;
    device const uint4 *gp = reinterpret_cast<device const uint4 *>(
        gate_packed + ulong(wrow) * words);
    device const uint4 *up = reinterpret_cast<device const uint4 *>(
        up_packed + ulong(wrow) * words);
    const device ushort *gscales = gate_scales + ulong(wrow) * groups;
    const device ushort *gbiases = gate_biases + ulong(wrow) * groups;
    const device ushort *uscales = up_scales + ulong(wrow) * groups;
    const device ushort *ubiases = up_biases + ulong(wrow) * groups;
    const bool active = n0 < outcols;
    float gsum[R];
    float usum[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        gsum[r] = 0.0f;
        usum[r] = 0.0f;
    }
    for (uint bbase = 0u; bbase < nblocks; bbase += 32u) {
        const uint chunk = min(32u, nblocks - bbase);
        const uint chunk_halves = chunk * 32u;
        const uint per_row = chunk_halves >> 3u;
        const uint total_vec = live * per_row;
        for (uint v = tid; v < total_vec; v += 256u) {
            const uint row = v / per_row;
            const uint off = v - row * per_row;
            const uint4 val = *reinterpret_cast<device const uint4 *>(
                x + ulong(start + row) * input_cols + ulong(bbase) * 32ul + ulong(off) * 8ul);
            *reinterpret_cast<threadgroup uint4 *>(
                xs + ulong(row) * chunk_halves + ulong(off) * 8ul) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active && lane < chunk) {
            const uint block = bbase + lane;
            const uint4 gwv = gp[block];
            const uint4 uwv = up[block];
            const uint grp = block >> 1u;
            const half gsc = half(bf16_value(gscales[grp]));
            const half gbi = half(bf16_value(gbiases[grp]));
            const half usc = half(bf16_value(uscales[grp]));
            const half ubi = half(bf16_value(ubiases[grp]));
            const half2 gsc2 = half2(gsc);
            const half2 gbi2 = half2(gbi);
            const half2 usc2 = half2(usc);
            const half2 ubi2 = half2(ubi);
            const uint gws[4] = {gwv.x, gwv.y, gwv.z, gwv.w};
            const uint uws[4] = {uwv.x, uwv.y, uwv.z, uwv.w};
            #pragma unroll
            for (uint wi = 0u; wi < 4u; ++wi) {
                const uint wg = gws[wi];
                const uint pg0 = (wg & 0xFu) | ((wg & 0xF0u) << 12u);
                const uint pg1 = ((wg >> 8u) & 0xFu) | (((wg >> 8u) & 0xF0u) << 12u);
                const uint pg2 = ((wg >> 16u) & 0xFu) | (((wg >> 16u) & 0xF0u) << 12u);
                const uint pg3 = ((wg >> 24u) & 0xFu) | (((wg >> 24u) & 0xF0u) << 12u);
                const half2 go0 = fma(as_type<half2>(pg0 | 0x64006400u) - half2(1024.0h), gsc2, gbi2);
                const half2 go1 = fma(as_type<half2>(pg1 | 0x64006400u) - half2(1024.0h), gsc2, gbi2);
                const half2 go2 = fma(as_type<half2>(pg2 | 0x64006400u) - half2(1024.0h), gsc2, gbi2);
                const half2 go3 = fma(as_type<half2>(pg3 | 0x64006400u) - half2(1024.0h), gsc2, gbi2);
                const uint wu = uws[wi];
                const uint pu0 = (wu & 0xFu) | ((wu & 0xF0u) << 12u);
                const uint pu1 = ((wu >> 8u) & 0xFu) | (((wu >> 8u) & 0xF0u) << 12u);
                const uint pu2 = ((wu >> 16u) & 0xFu) | (((wu >> 16u) & 0xF0u) << 12u);
                const uint pu3 = ((wu >> 24u) & 0xFu) | (((wu >> 24u) & 0xF0u) << 12u);
                const half2 uo0 = fma(as_type<half2>(pu0 | 0x64006400u) - half2(1024.0h), usc2, ubi2);
                const half2 uo1 = fma(as_type<half2>(pu1 | 0x64006400u) - half2(1024.0h), usc2, ubi2);
                const half2 uo2 = fma(as_type<half2>(pu2 | 0x64006400u) - half2(1024.0h), usc2, ubi2);
                const half2 uo3 = fma(as_type<half2>(pu3 | 0x64006400u) - half2(1024.0h), usc2, ubi2);
                const uint xoff = lane * 32u + wi * 8u;
                const float2 g0 = float2(go0);
                const float2 g1 = float2(go1);
                const float2 g2 = float2(go2);
                const float2 g3 = float2(go3);
                const float2 u0 = float2(uo0);
                const float2 u1 = float2(uo1);
                const float2 u2 = float2(uo2);
                const float2 u3 = float2(uo3);
                #pragma unroll
                for (uint r = 0u; r < R; ++r) {
                    if (r >= live) break;
                    const threadgroup half2 *xp = reinterpret_cast<threadgroup const half2 *>(
                        xs + ulong(r) * chunk_halves + xoff);
                    const float2 x0 = float2(xp[0]);
                    const float2 x1 = float2(xp[1]);
                    const float2 x2 = float2(xp[2]);
                    const float2 x3 = float2(xp[3]);
                    gsum[r] += g0.x * x0.x + g0.y * x0.y + g1.x * x1.x + g1.y * x1.y
                             + g2.x * x2.x + g2.y * x2.y + g3.x * x3.x + g3.y * x3.y;
                    usum[r] += u0.x * x0.x + u0.y * x0.y + u1.x * x1.x + u1.y * x1.y
                             + u2.x * x2.x + u2.y * x2.y + u3.x * x3.x + u3.y * x3.y;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) return;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        const float g = simd_sum(gsum[r]);
        const float u = simd_sum(usum[r]);
        if (lane == 0u) {
            const uint prow = start + r;
            const float raw = (g / (1.0f + exp(-g))) * u;
            const float value = ApplyPw ? raw * pw[prow] : raw;
            act[ulong(prow) * outcols + n0] = half(value);
        }
    }
}

kernel void moe_q4_gate_up_col_smem(device const uint *gate_packed [[buffer(0)]],
                                    device const ushort *gate_scales [[buffer(1)]],
                                    device const ushort *gate_biases [[buffer(2)]],
                                    device const uint *up_packed [[buffer(3)]],
                                    device const ushort *up_scales [[buffer(4)]],
                                    device const ushort *up_biases [[buffer(5)]],
                                    device half *x [[buffer(6)]],
                                    device const uint *padded [[buffer(7)]],
                                    device const uint *tiles [[buffer(8)]],
                                    device const float *pw [[buffer(9)]],
                                    device half *act [[buffer(10)]],
                                    device const uint *counts [[buffer(11)]],
                                    constant uint *p [[buffer(12)]],
                                    threadgroup half *xs [[threadgroup(0)]],
                                    uint flat [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint warp = tid >> 5u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint n0 = col_tile * 8u + warp;
    if (live == 1u) {
        moe_col_gate_up_smem_run<1>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                    up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    } else if (live == 2u) {
        moe_col_gate_up_smem_run<2>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                    up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    } else if (live <= 4u) {
        moe_col_gate_up_smem_run<4>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                    up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    } else if (live <= 8u) {
        moe_col_gate_up_smem_run<8>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                    up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    } else {
        moe_col_gate_up_smem_run<16>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                     up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    }
}

kernel void moe_q4_gate_up_col_smem_tree(device const uint *gate_packed [[buffer(0)]],
                                        device const ushort *gate_scales [[buffer(1)]],
                                        device const ushort *gate_biases [[buffer(2)]],
                                        device const uint *up_packed [[buffer(3)]],
                                        device const ushort *up_scales [[buffer(4)]],
                                        device const ushort *up_biases [[buffer(5)]],
                                        device half *x [[buffer(6)]],
                                        device const uint *padded [[buffer(7)]],
                                        device const uint *tiles [[buffer(8)]],
                                        device const float *pw [[buffer(9)]],
                                        device half *act [[buffer(10)]],
                                        device const uint *counts [[buffer(11)]],
                                        constant uint *p [[buffer(12)]],
                                        device const uint *sg_packed [[buffer(13)]],
                                        device const ushort *sg_scales [[buffer(14)]],
                                        device const ushort *sg_biases [[buffer(15)]],
                                        device const uint *su_packed [[buffer(16)]],
                                        device const ushort *su_scales [[buffer(17)]],
                                        device const ushort *su_biases [[buffer(18)]],
                                        device half *shared_x [[buffer(19)]],
                                        device half *shared_act [[buffer(20)]],
                                        device const uint *args [[buffer(21)]],
                                        threadgroup half *xs [[threadgroup(0)]],
                                        uint flat [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint rows = p[5];
    const uint warp = tid >> 5u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint n0 = col_tile * 8u + warp;
    if (n0 >= p[1]) return;
    if (tile_idx >= args[11]) {
        if (flat >= (args[11] + 1u) * xtiles) return;
        if (rows == 1u) {
            moe_col_gate_up_smem_run<1, false>(sg_packed, sg_scales, sg_biases, su_packed, su_scales,
                                               su_biases, shared_x, pw, shared_act, p, 0u, rows, 0u, n0, tid, xs);
        } else if (rows == 2u) {
            moe_col_gate_up_smem_run<2, false>(sg_packed, sg_scales, sg_biases, su_packed, su_scales,
                                               su_biases, shared_x, pw, shared_act, p, 0u, rows, 0u, n0, tid, xs);
        } else if (rows <= 4u) {
            moe_col_gate_up_smem_run<4, false>(sg_packed, sg_scales, sg_biases, su_packed, su_scales,
                                               su_biases, shared_x, pw, shared_act, p, 0u, rows, 0u, n0, tid, xs);
        } else {
            moe_col_gate_up_smem_run<8, false>(sg_packed, sg_scales, sg_biases, su_packed, su_scales,
                                               su_biases, shared_x, pw, shared_act, p, 0u, rows, 0u, n0, tid, xs);
        }
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    if (live == 1u) {
        moe_col_gate_up_smem_run<1>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                    up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    } else if (live == 2u) {
        moe_col_gate_up_smem_run<2>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                    up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    } else if (live <= 4u) {
        moe_col_gate_up_smem_run<4>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                    up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    } else if (live <= 8u) {
        moe_col_gate_up_smem_run<8>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                    up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    } else {
        moe_col_gate_up_smem_run<16>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                     up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    }
}


kernel void moe_q4_gate_up_col_smem_tree4(device const uint *gate_packed [[buffer(0)]],
                                        device const ushort *gate_scales [[buffer(1)]],
                                        device const ushort *gate_biases [[buffer(2)]],
                                        device const uint *up_packed [[buffer(3)]],
                                        device const ushort *up_scales [[buffer(4)]],
                                        device const ushort *up_biases [[buffer(5)]],
                                        device half *x [[buffer(6)]],
                                        device const uint *padded [[buffer(7)]],
                                        device const uint *tiles [[buffer(8)]],
                                        device const float *pw [[buffer(9)]],
                                        device half *act [[buffer(10)]],
                                        device const uint *counts [[buffer(11)]],
                                        constant uint *p [[buffer(12)]],
                                        device const uint *sg_packed [[buffer(13)]],
                                        device const ushort *sg_scales [[buffer(14)]],
                                        device const ushort *sg_biases [[buffer(15)]],
                                        device const uint *su_packed [[buffer(16)]],
                                        device const ushort *su_scales [[buffer(17)]],
                                        device const ushort *su_biases [[buffer(18)]],
                                        device half *shared_x [[buffer(19)]],
                                        device half *shared_act [[buffer(20)]],
                                        device const uint *args [[buffer(21)]],
                                        threadgroup half *xs [[threadgroup(0)]],
                                        uint flat [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint rows = p[5];
    const uint warp = tid >> 5u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint n0 = col_tile * 8u + warp;
    if (n0 >= p[1]) return;
    if (tile_idx >= args[11]) {
        if (flat >= (args[11] + 1u) * xtiles) return;
        const uint first = min(rows, 4u);
        if (first == 1u) {
            moe_col_gate_up_smem_run<1, false>(sg_packed, sg_scales, sg_biases, su_packed, su_scales,
                                               su_biases, shared_x, pw, shared_act, p, 0u, 1u, 0u, n0, tid, xs);
        } else if (first == 2u) {
            moe_col_gate_up_smem_run<2, false>(sg_packed, sg_scales, sg_biases, su_packed, su_scales,
                                               su_biases, shared_x, pw, shared_act, p, 0u, 2u, 0u, n0, tid, xs);
        } else {
            moe_col_gate_up_smem_run<4, false>(sg_packed, sg_scales, sg_biases, su_packed, su_scales,
                                               su_biases, shared_x, pw, shared_act, p, 0u, first, 0u, n0, tid, xs);
        }
        if (rows > 4u) {
            moe_col_gate_up_smem_run<4, false>(sg_packed, sg_scales, sg_biases, su_packed, su_scales,
                                               su_biases, shared_x, pw, shared_act, p, 0u, rows - 4u, 4u, n0, tid, xs);
        }
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    if (live == 1u) {
        moe_col_gate_up_smem_run<1>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                    up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    } else if (live == 2u) {
        moe_col_gate_up_smem_run<2>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                    up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    } else {
        moe_col_gate_up_smem_run<4>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                    up_biases, x, pw, act, p, expert, live, start, n0, tid, xs);
    }
}

template <uint R>
inline void moe_col_down_run(device const uint *packed, device const ushort *scales,
                             device const ushort *biases, device half *x,
                             device float *out, constant uint *p,
                             uint expert, uint live, uint start, uint n0, uint lane) {
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint wrow = expert * outcols + n0;
    const uint words = input_cols >> 3u;
    const uint nblocks = words >> 2u;
    const uint groups = input_cols >> 6u;
    device const uint4 *wp = reinterpret_cast<device const uint4 *>(
        packed + ulong(wrow) * words);
    device const ushort *sp = scales + ulong(wrow) * groups;
    device const ushort *bp = biases + ulong(wrow) * groups;
    float sums[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) sums[r] = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const uint4 wv = wp[b];
        const uint grp = b >> 1u;
        const half sc = half(bf16_value(sp[grp]));
        const half bi = half(bf16_value(bp[grp]));
        const half2 sc2 = half2(sc);
        const half2 bi2 = half2(bi);
        const uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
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
            const uint xoff = b * 32u + wi * 8u;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= live) break;
                device const half2 *xp = reinterpret_cast<device const half2 *>(
                    x + ulong(start + r) * input_cols + xoff);
                const float2 x0 = float2(xp[0]);
                const float2 x1 = float2(xp[1]);
                const float2 x2 = float2(xp[2]);
                const float2 x3 = float2(xp[3]);
                const float2 f0 = float2(o0);
                const float2 f1 = float2(o1);
                const float2 f2 = float2(o2);
                const float2 f3 = float2(o3);
                sums[r] += f0.x * x0.x + f0.y * x0.y + f1.x * x1.x + f1.y * x1.y
                         + f2.x * x2.x + f2.y * x2.y + f3.x * x3.x + f3.y * x3.y;
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        const float total = simd_sum(sums[r]);
        if (lane == 0u) {
            const uint prow = start + r;
            out[ulong(prow) * outcols + n0] = total;
        }
    }
}

kernel void moe_q4_down_col(device const uint *packed [[buffer(0)]],
                            device const ushort *scales [[buffer(1)]],
                            device const ushort *biases [[buffer(2)]],
                            device half *x [[buffer(3)]],
                            device const uint *padded [[buffer(4)]],
                            device const uint *tiles [[buffer(5)]],
                            device const uint *counts [[buffer(6)]],
                            device float *out [[buffer(7)]],
                            constant uint *p [[buffer(8)]],
                            uint flat [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint n0 = col_tile * 8u + warp;
    if (n0 >= p[1]) return;
    if (live == 1u) {
        moe_col_down_run<1>(packed, scales, biases, x, out, p, expert, live, start, n0, lane);
    } else if (live == 2u) {
        moe_col_down_run<2>(packed, scales, biases, x, out, p, expert, live, start, n0, lane);
    } else if (live <= 4u) {
        moe_col_down_run<4>(packed, scales, biases, x, out, p, expert, live, start, n0, lane);
    } else if (live <= 8u) {
        moe_col_down_run<8>(packed, scales, biases, x, out, p, expert, live, start, n0, lane);
    } else {
        moe_col_down_run<16>(packed, scales, biases, x, out, p, expert, live, start, n0, lane);
    }
}

// Coalesced half-warp column down tile for short blocks: each lane owns one
// 32-value block of a 512-wide expert row, two adjacent columns share a warp.
template <uint R>
inline void moe_col2_down_run(device const uint *packed,
                              device const ushort *scales,
                              device const ushort *biases,
                              device half *x, device float *out,
                              uint expert, uint live, uint start,
                              uint col, uint block, uint lane_lo) {
    const uint input_cols = 512u;
    const uint outcols = 2048u;
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    const uint wrow = expert * outcols + col;
    device const uint *wp = packed + ulong(wrow) * words;
    const uint4 wv = reinterpret_cast<device const uint4 *>(wp)[block];
    const uint grp = block >> 1u;
    const half sc = half(bf16_value(scales[ulong(wrow) * groups + grp]));
    const half bi = half(bf16_value(biases[ulong(wrow) * groups + grp]));
    const half2 sc2 = half2(sc);
    const half2 bi2 = half2(bi);
    const uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
    float sums[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) sums[r] = 0.0f;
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
        const float2 f0 = float2(o0);
        const float2 f1 = float2(o1);
        const float2 f2 = float2(o2);
        const float2 f3 = float2(o3);
        const uint xoff = block * 32u + wi * 8u;
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r >= live) break;
            device const half2 *xp = reinterpret_cast<device const half2 *>(
                x + ulong(start + r) * input_cols + xoff);
            const float2 x0 = float2(xp[0]);
            const float2 x1 = float2(xp[1]);
            const float2 x2 = float2(xp[2]);
            const float2 x3 = float2(xp[3]);
            sums[r] += f0.x * x0.x + f0.y * x0.y + f1.x * x1.x + f1.y * x1.y
                     + f2.x * x2.x + f2.y * x2.y + f3.x * x3.x + f3.y * x3.y;
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        float total = sums[r];
        total += simd_shuffle_xor(total, 8u);
        total += simd_shuffle_xor(total, 4u);
        total += simd_shuffle_xor(total, 2u);
        total += simd_shuffle_xor(total, 1u);
        if (lane_lo == 0u) {
            const uint prow = start + r;
            out[ulong(prow) * outcols + col] = total;
        }
    }
}

kernel void moe_q4_down_col2(device const uint *packed [[buffer(0)]],
                             device const ushort *scales [[buffer(1)]],
                             device const ushort *biases [[buffer(2)]],
                             device half *x [[buffer(3)]],
                             device const uint *padded [[buffer(4)]],
                             device const uint *tiles [[buffer(5)]],
                             device const uint *counts [[buffer(6)]],
                             device float *out [[buffer(7)]],
                             constant uint *p [[buffer(8)]],
                             uint flat [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    if (xtiles != 128u) {
        return;
    }
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint lane_hi = lane >> 4u;
    const uint lane_lo = lane & 15u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint col = col_tile * 16u + warp * 2u + lane_hi;
    if (live == 1u) {
        moe_col2_down_run<1>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, lane_lo);
    } else if (live == 2u) {
        moe_col2_down_run<2>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, lane_lo);
    } else if (live <= 4u) {
        moe_col2_down_run<4>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, lane_lo);
    } else {
        moe_col2_down_run<8>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, lane_lo);
    }
}

// Coalesced four-lane-per-column down tile for short blocks: four adjacent
// rows share a warp and each lane sums four 32-value blocks.
template <uint R>
inline void moe_col4_down_run(device const uint *packed,
                              device const ushort *scales,
                              device const ushort *biases,
                              device half *x, device float *out,
                              uint expert, uint live, uint start,
                              uint col, uint lane_lo) {
    const uint input_cols = 512u;
    const uint outcols = 2048u;
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    const uint wrow = expert * outcols + col;
    device const uint *wp = packed + ulong(wrow) * words;
    device const ushort *sp = scales + ulong(wrow) * groups;
    device const ushort *bp = biases + ulong(wrow) * groups;
    float sums[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) sums[r] = 0.0f;
    uint4 wvs[4];
    ushort scs[4];
    ushort bis[4];
    #pragma unroll
    for (uint bj = 0u; bj < 4u; ++bj) {
        const uint block = lane_lo + bj * 4u;
        wvs[bj] = reinterpret_cast<device const uint4 *>(wp)[block];
        const uint grp = block >> 1u;
        scs[bj] = sp[grp];
        bis[bj] = bp[grp];
    }
    #pragma unroll
    for (uint bj = 0u; bj < 4u; ++bj) {
        const uint block = lane_lo + bj * 4u;
        const uint4 wv = wvs[bj];
        const half sc = half(bf16_value(scs[bj]));
        const half bi = half(bf16_value(bis[bj]));
        const half2 sc2 = half2(sc);
        const half2 bi2 = half2(bi);
        const uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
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
            const float2 f0 = float2(o0);
            const float2 f1 = float2(o1);
            const float2 f2 = float2(o2);
            const float2 f3 = float2(o3);
            const uint xoff = block * 32u + wi * 8u;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= live) break;
                device const half2 *xp = reinterpret_cast<device const half2 *>(
                    x + ulong(start + r) * input_cols + xoff);
                const float2 x0 = float2(xp[0]);
                const float2 x1 = float2(xp[1]);
                const float2 x2 = float2(xp[2]);
                const float2 x3 = float2(xp[3]);
                sums[r] += f0.x * x0.x + f0.y * x0.y + f1.x * x1.x + f1.y * x1.y
                         + f2.x * x2.x + f2.y * x2.y + f3.x * x3.x + f3.y * x3.y;
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        float total = sums[r];
        total += simd_shuffle_xor(total, 2u);
        total += simd_shuffle_xor(total, 1u);
        if (lane_lo == 0u) {
            const uint prow = start + r;
            out[ulong(prow) * outcols + col] = total;
        }
    }
}

kernel void moe_q4_down_col4(device const uint *packed [[buffer(0)]],
                             device const ushort *scales [[buffer(1)]],
                             device const ushort *biases [[buffer(2)]],
                             device half *x [[buffer(3)]],
                             device const uint *padded [[buffer(4)]],
                             device const uint *tiles [[buffer(5)]],
                             device const uint *counts [[buffer(6)]],
                             device float *out [[buffer(7)]],
                             constant uint *p [[buffer(8)]],
                             uint flat [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    if (xtiles != 32u) return;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint lane_lo = lane & 3u;
    const uint col_in_warp = lane >> 2u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint col = col_tile * 64u + warp * 8u + col_in_warp;
    if (live == 1u) {
        moe_col4_down_run<1>(packed, scales, biases, x, out, expert, live, start, col, lane_lo);
    } else if (live == 2u) {
        moe_col4_down_run<2>(packed, scales, biases, x, out, expert, live, start, col, lane_lo);
    } else if (live <= 4u) {
        moe_col4_down_run<4>(packed, scales, biases, x, out, expert, live, start, col, lane_lo);
    } else if (live <= 8u) {
        moe_col4_down_run<8>(packed, scales, biases, x, out, expert, live, start, col, lane_lo);
    } else {
        moe_col4_down_run<16>(packed, scales, biases, x, out, expert, live, start, col, lane_lo);
    }
}

// Shared-staged four-lane down tile: one threadgroup stages the live act rows
// once for its 64 output columns.
template <uint R>
inline void moe_col4_down_smem_run(device const uint *packed,
                                   device const ushort *scales,
                                   device const ushort *biases,
                                   device half *x, device float *out,
                                   uint expert, uint live, uint start,
                                   uint col, uint lane_lo, uint tid,
                                   threadgroup half *xs) {
    constexpr uint input_cols = 512u;
    constexpr uint outcols = 2048u;
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    const uint total_vec = live * (input_cols >> 3u);
    for (uint v = tid; v < total_vec; v += 256u) {
        const uint64_t at = ulong(v) * 8ul;
        const uint4 val = *reinterpret_cast<device const uint4 *>(x + ulong(start) * input_cols + at);
        *reinterpret_cast<threadgroup uint4 *>(xs + at) = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint wrow = expert * outcols + col;
    device const uint *wp = packed + ulong(wrow) * words;
    device const ushort *sp = scales + ulong(wrow) * groups;
    device const ushort *bp = biases + ulong(wrow) * groups;
    float sums[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) sums[r] = 0.0f;
    uint4 wvs[4];
    ushort scs[4];
    ushort bis[4];
    #pragma unroll
    for (uint bj = 0u; bj < 4u; ++bj) {
        const uint block = lane_lo + bj * 4u;
        wvs[bj] = reinterpret_cast<device const uint4 *>(wp)[block];
        const uint grp = block >> 1u;
        scs[bj] = sp[grp];
        bis[bj] = bp[grp];
    }
    #pragma unroll
    for (uint bj = 0u; bj < 4u; ++bj) {
        const uint block = lane_lo + bj * 4u;
        const uint4 wv = wvs[bj];
        const half sc = half(bf16_value(scs[bj]));
        const half bi = half(bf16_value(bis[bj]));
        const half2 sc2 = half2(sc);
        const half2 bi2 = half2(bi);
        const uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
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
            const float2 f0 = float2(o0);
            const float2 f1 = float2(o1);
            const float2 f2 = float2(o2);
            const float2 f3 = float2(o3);
            const uint xoff = block * 32u + wi * 8u;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= live) break;
                const threadgroup half2 *xp = reinterpret_cast<threadgroup const half2 *>(
                    xs + ulong(r) * input_cols + xoff);
                const float2 x0 = float2(xp[0]);
                const float2 x1 = float2(xp[1]);
                const float2 x2 = float2(xp[2]);
                const float2 x3 = float2(xp[3]);
                sums[r] += f0.x * x0.x + f0.y * x0.y + f1.x * x1.x + f1.y * x1.y
                         + f2.x * x2.x + f2.y * x2.y + f3.x * x3.x + f3.y * x3.y;
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        float total = sums[r];
        total += simd_shuffle_xor(total, 2u);
        total += simd_shuffle_xor(total, 1u);
        if (lane_lo == 0u) {
            const uint prow = start + r;
            out[ulong(prow) * outcols + col] = total;
        }
    }
}

kernel void moe_q4_down_col4_smem(device const uint *packed [[buffer(0)]],
                                  device const ushort *scales [[buffer(1)]],
                                  device const ushort *biases [[buffer(2)]],
                                  device half *x [[buffer(3)]],
                                  device const uint *padded [[buffer(4)]],
                                  device const uint *tiles [[buffer(5)]],
                                  device const uint *counts [[buffer(6)]],
                                  device float *out [[buffer(7)]],
                                  constant uint *p [[buffer(8)]],
                                  threadgroup half *xs [[threadgroup(0)]],
                                  uint flat [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    if (xtiles != 32u) return;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint lane_lo = lane & 3u;
    const uint col_in_warp = lane >> 2u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint col = col_tile * 64u + warp * 8u + col_in_warp;
    if (live == 1u) {
        moe_col4_down_smem_run<1>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    } else if (live == 2u) {
        moe_col4_down_smem_run<2>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    } else if (live <= 4u) {
        moe_col4_down_smem_run<4>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    } else if (live <= 8u) {
        moe_col4_down_smem_run<8>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    } else {
        moe_col4_down_smem_run<16>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    }
}

kernel void moe_q4_down_col4_smem_tree(device const uint *packed [[buffer(0)]],
                                     device const ushort *scales [[buffer(1)]],
                                     device const ushort *biases [[buffer(2)]],
                                     device half *x [[buffer(3)]],
                                     device const uint *padded [[buffer(4)]],
                                     device const uint *tiles [[buffer(5)]],
                                     device const uint *counts [[buffer(6)]],
                                     device float *out [[buffer(7)]],
                                     constant uint *p [[buffer(8)]],
                                     device const uint *sd_packed [[buffer(9)]],
                                     device const ushort *sd_scales [[buffer(10)]],
                                     device const ushort *sd_biases [[buffer(11)]],
                                     device half *shared_x [[buffer(12)]],
                                     device float *shared_out [[buffer(13)]],
                                     device const uint *args [[buffer(14)]],
                                     threadgroup half *xs [[threadgroup(0)]],
                                     uint flat [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint rows = p[5];
    if (xtiles != 32u) return;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint lane_lo = lane & 3u;
    const uint col_in_warp = lane >> 2u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint col = col_tile * 64u + warp * 8u + col_in_warp;
    if (tile_idx >= args[11]) {
        if (flat >= (args[11] + 1u) * xtiles || col >= p[1]) return;
        if (rows == 1u) {
            moe_col4_down_smem_run<1>(sd_packed, sd_scales, sd_biases, shared_x, shared_out,
                                      0u, rows, 0u, col, lane_lo, tid, xs);
        } else if (rows == 2u) {
            moe_col4_down_smem_run<2>(sd_packed, sd_scales, sd_biases, shared_x, shared_out,
                                      0u, rows, 0u, col, lane_lo, tid, xs);
        } else if (rows <= 4u) {
            moe_col4_down_smem_run<4>(sd_packed, sd_scales, sd_biases, shared_x, shared_out,
                                      0u, rows, 0u, col, lane_lo, tid, xs);
        } else if (rows <= 8u) {
            moe_col4_down_smem_run<8>(sd_packed, sd_scales, sd_biases, shared_x, shared_out,
                                      0u, rows, 0u, col, lane_lo, tid, xs);
        } else {
            moe_col4_down_smem_run<16>(sd_packed, sd_scales, sd_biases, shared_x, shared_out,
                                       0u, rows, 0u, col, lane_lo, tid, xs);
        }
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    if (live == 1u) {
        moe_col4_down_smem_run<1>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    } else if (live == 2u) {
        moe_col4_down_smem_run<2>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    } else if (live <= 4u) {
        moe_col4_down_smem_run<4>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    } else if (live <= 8u) {
        moe_col4_down_smem_run<8>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    } else {
        moe_col4_down_smem_run<16>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    }
}


kernel void moe_q4_down_col4_smem_tree4(device const uint *packed [[buffer(0)]],
                                     device const ushort *scales [[buffer(1)]],
                                     device const ushort *biases [[buffer(2)]],
                                     device half *x [[buffer(3)]],
                                     device const uint *padded [[buffer(4)]],
                                     device const uint *tiles [[buffer(5)]],
                                     device const uint *counts [[buffer(6)]],
                                     device float *out [[buffer(7)]],
                                     constant uint *p [[buffer(8)]],
                                     device const uint *sd_packed [[buffer(9)]],
                                     device const ushort *sd_scales [[buffer(10)]],
                                     device const ushort *sd_biases [[buffer(11)]],
                                     device half *shared_x [[buffer(12)]],
                                     device float *shared_out [[buffer(13)]],
                                     device const uint *args [[buffer(14)]],
                                     threadgroup half *xs [[threadgroup(0)]],
                                     uint flat [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint rows = p[5];
    if (xtiles != 32u) return;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint lane_lo = lane & 3u;
    const uint col_in_warp = lane >> 2u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint col = col_tile * 64u + warp * 8u + col_in_warp;
    if (tile_idx >= args[11]) {
        if (flat >= (args[11] + 1u) * xtiles || col >= p[1]) return;
        const uint first = min(rows, 4u);
        if (first == 1u) {
            moe_col4_down_smem_run<1>(sd_packed, sd_scales, sd_biases, shared_x, shared_out,
                                      0u, 1u, 0u, col, lane_lo, tid, xs);
        } else if (first == 2u) {
            moe_col4_down_smem_run<2>(sd_packed, sd_scales, sd_biases, shared_x, shared_out,
                                      0u, 2u, 0u, col, lane_lo, tid, xs);
        } else {
            moe_col4_down_smem_run<4>(sd_packed, sd_scales, sd_biases, shared_x, shared_out,
                                      0u, first, 0u, col, lane_lo, tid, xs);
        }
        if (rows > 4u) {
            moe_col4_down_smem_run<4>(sd_packed, sd_scales, sd_biases, shared_x, shared_out,
                                      0u, rows - 4u, 4u, col, lane_lo, tid, xs);
        }
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    if (live == 1u) {
        moe_col4_down_smem_run<1>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    } else if (live == 2u) {
        moe_col4_down_smem_run<2>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    } else {
        moe_col4_down_smem_run<4>(packed, scales, biases, x, out, expert, live, start, col, lane_lo, tid, xs);
    }
}

// Gathers float routed rows into the padded expert layout.
kernel void moe_gather_float(device const float *src [[buffer(0)]],
                             device const uint *slot [[buffer(1)]],
                             device float *dst [[buffer(2)]],
                             constant uint *p [[buffer(3)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint top_k = p[1];
    const uint rows = p[2];
    const uint row = tgid >> 1u;
    const uint part = tgid & 1u;
    if (row >= rows) {
        return;
    }
    const uint words = cols >> 2u;
    device const float4 *s = reinterpret_cast<device const float4 *>(src + row * cols);
    device float4 *d = reinterpret_cast<device float4 *>(dst);
    const uint slots = row * top_k;
    for (uint w = tid; w < words; w += 256u) {
        const float4 v = s[w];
        for (uint j = part; j < top_k; j += 2u) {
            const uint wide = slot[slots + j];
            d[ulong(wide) * words + w] = v;
        }
    }
}

// Sums each 32-value block of a route row into its padded slot row.
// p = [cols, top_k, from_wide]
kernel void moe_slot_sums_f(device const float *src [[buffer(0)]],
                            device const uint *slot [[buffer(1)]],
                            device float *sums [[buffer(2)]],
                            constant uint *p [[buffer(3)]],
                            uint tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint cols = p[0];
    const uint blocks = cols >> 5u;
    if (tid >= blocks * 4u) {
        return;
    }
    const uint top_k = p[1];
    const uint wide = slot[tgid];
    const uint row = p[2] != 0u ? wide : tgid / top_k;
    const uint b = tid >> 2u;
    const uint part = tid & 3u;
    device const float4 *xp = reinterpret_cast<device const float4 *>(
        src + ulong(row) * cols + b * 32u + part * 8u);
    const float4 a = xp[0];
    const float4 c = xp[1];
    float sum = a.x + a.y + a.z + a.w + c.x + c.y + c.z + c.w;
    sum += simd_shuffle_xor(sum, 1u);
    sum += simd_shuffle_xor(sum, 2u);
    if (part == 0u) {
        sums[ulong(wide) * blocks + b] = sum;
    }
}

template <uint R>
inline void moe_col_gate_up_run_f(device const uint *gate_packed,
                                  device const ushort *gate_scales,
                                  device const ushort *gate_biases,
                                  device const uint *up_packed,
                                  device const ushort *up_scales,
                                  device const ushort *up_biases,
                                  device const float *x, device const float *pw,
                                  device float *act, device const float *xsums,
                                  constant uint *p,
                                  uint expert, uint live, uint start, uint n0,
                                  uint lane) {
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint wrow = expert * outcols + n0;
    const uint words = input_cols >> 3u;
    const uint nblocks = words >> 2u;
    const uint groups = input_cols >> 6u;
    device const uint4 *gp = reinterpret_cast<device const uint4 *>(
        gate_packed + ulong(wrow) * words);
    device const uint4 *up = reinterpret_cast<device const uint4 *>(
        up_packed + ulong(wrow) * words);
    device const ushort *gscales = gate_scales + ulong(wrow) * groups;
    device const ushort *gbiases = gate_biases + ulong(wrow) * groups;
    device const ushort *uscales = up_scales + ulong(wrow) * groups;
    device const ushort *ubiases = up_biases + ulong(wrow) * groups;
    float gsum[R];
    float usum[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        gsum[r] = 0.0f;
        usum[r] = 0.0f;
    }
    uint4 gw = lane < nblocks ? gp[lane] : uint4(0u);
    uint4 uw = lane < nblocks ? up[lane] : uint4(0u);
    ushort gsb = lane < nblocks ? gscales[lane >> 1u] : ushort(0u);
    ushort gbb = lane < nblocks ? gbiases[lane >> 1u] : ushort(0u);
    ushort usb = lane < nblocks ? uscales[lane >> 1u] : ushort(0u);
    ushort ubb = lane < nblocks ? ubiases[lane >> 1u] : ushort(0u);
    for (uint b = lane; b < nblocks; b += 32u) {
        const uint nb = b + 32u;
        uint4 ngw = gw;
        uint4 nuw = uw;
        ushort ngsb = gsb;
        ushort ngbb = gbb;
        ushort nusb = usb;
        ushort nubb = ubb;
        if (nb < nblocks) {
            ngw = gp[nb];
            nuw = up[nb];
            ngsb = gscales[nb >> 1u];
            ngbb = gbiases[nb >> 1u];
            nusb = uscales[nb >> 1u];
            nubb = ubiases[nb >> 1u];
        }
        const float gsc = bf16_value(gsb);
        const float gbi = bf16_value(gbb);
        const float usc = bf16_value(usb);
        const float ubi = bf16_value(ubb);
        const uint gws[4] = {gw.x, gw.y, gw.z, gw.w};
        const uint uws[4] = {uw.x, uw.y, uw.z, uw.w};
        float dg[R];
        float du[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            dg[r] = 0.0f;
            du[r] = 0.0f;
        }
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint wg = gws[wi];
            const uint wu = uws[wi];
            const float4 gg0 = q4f_quad(wg, 0u);
            const float4 gg1 = q4f_quad(wg, 16u);
            const float4 uu0 = q4f_quad(wu, 0u);
            const float4 uu1 = q4f_quad(wu, 16u);
            const uint xoff = b * 32u + wi * 8u;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= live) break;
                device const float *xp = x + ulong(start + r) * input_cols + xoff;
                const float4 xa = *reinterpret_cast<device const float4 *>(xp);
                const float4 xb = *reinterpret_cast<device const float4 *>(xp + 4u);
                dg[r] += gg0.x * xa.x + gg0.y * xa.y + gg0.z * xa.z + gg0.w * xa.w
                       + gg1.x * xb.x + gg1.y * xb.y + gg1.z * xb.z + gg1.w * xb.w;
                du[r] += uu0.x * xa.x + uu0.y * xa.y + uu0.z * xa.z + uu0.w * xa.w
                       + uu1.x * xb.x + uu1.y * xb.y + uu1.z * xb.z + uu1.w * xb.w;
            }
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r >= live) break;
            const float xs = xsums[ulong(start + r) * nblocks + b];
            gsum[r] += dg[r] * gsc + gbi * xs;
            usum[r] += du[r] * usc + ubi * xs;
        }
        gw = ngw;
        uw = nuw;
        gsb = ngsb;
        gbb = ngbb;
        usb = nusb;
        ubb = nubb;
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        const float g = simd_sum(gsum[r]);
        const float u = simd_sum(usum[r]);
        if (lane == 0u) {
            const uint prow = start + r;
            const float value = (g / (1.0f + exp(-g))) * u * pw[prow];
            act[ulong(prow) * outcols + n0] = value;
        }
    }
}

// Two output columns per warp share each float x load.
template <uint R>
inline void moe_col_gate_up_run_f2(device const uint *gate_packed,
                                   device const ushort *gate_scales,
                                   device const ushort *gate_biases,
                                   device const uint *up_packed,
                                   device const ushort *up_scales,
                                   device const ushort *up_biases,
                                   device const float *x, device const float *pw,
                                   device float *act, device const float *xsums,
                                   constant uint *p,
                                   uint expert, uint live, uint start, uint n0,
                                   uint lane) {
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint words = input_cols >> 3u;
    const uint nblocks = words >> 2u;
    const uint groups = input_cols >> 6u;
    const uint wr0 = expert * outcols + n0;
    const uint wr1 = wr0 + 1u;
    device const uint4 *gp0 = reinterpret_cast<device const uint4 *>(gate_packed + ulong(wr0) * words);
    device const uint4 *up0 = reinterpret_cast<device const uint4 *>(up_packed + ulong(wr0) * words);
    device const uint4 *gp1 = reinterpret_cast<device const uint4 *>(gate_packed + ulong(wr1) * words);
    device const uint4 *up1 = reinterpret_cast<device const uint4 *>(up_packed + ulong(wr1) * words);
    device const ushort *gsc0 = gate_scales + ulong(wr0) * groups;
    device const ushort *gbi0 = gate_biases + ulong(wr0) * groups;
    device const ushort *usc0 = up_scales + ulong(wr0) * groups;
    device const ushort *ubi0 = up_biases + ulong(wr0) * groups;
    device const ushort *gsc1 = gate_scales + ulong(wr1) * groups;
    device const ushort *gbi1 = gate_biases + ulong(wr1) * groups;
    device const ushort *usc1 = up_scales + ulong(wr1) * groups;
    device const ushort *ubi1 = up_biases + ulong(wr1) * groups;
    float gsum0[R];
    float usum0[R];
    float gsum1[R];
    float usum1[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        gsum0[r] = 0.0f;
        usum0[r] = 0.0f;
        gsum1[r] = 0.0f;
        usum1[r] = 0.0f;
    }
    for (uint b = lane; b < nblocks; b += 32u) {
        const uint4 gw0 = gp0[b];
        const uint4 uw0 = up0[b];
        const uint4 gw1 = gp1[b];
        const uint4 uw1 = up1[b];
        const float gs0 = bf16_value(gsc0[b >> 1u]);
        const float gb0 = bf16_value(gbi0[b >> 1u]);
        const float us0 = bf16_value(usc0[b >> 1u]);
        const float ub0 = bf16_value(ubi0[b >> 1u]);
        const float gs1 = bf16_value(gsc1[b >> 1u]);
        const float gb1 = bf16_value(gbi1[b >> 1u]);
        const float us1 = bf16_value(usc1[b >> 1u]);
        const float ub1 = bf16_value(ubi1[b >> 1u]);
        const uint g0w[4] = {gw0.x, gw0.y, gw0.z, gw0.w};
        const uint u0w[4] = {uw0.x, uw0.y, uw0.z, uw0.w};
        const uint g1w[4] = {gw1.x, gw1.y, gw1.z, gw1.w};
        const uint u1w[4] = {uw1.x, uw1.y, uw1.z, uw1.w};
        float dg0[R];
        float du0[R];
        float dg1[R];
        float du1[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            dg0[r] = 0.0f;
            du0[r] = 0.0f;
            dg1[r] = 0.0f;
            du1[r] = 0.0f;
        }
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint wg0 = g0w[wi];
            const uint wu0 = u0w[wi];
            const uint wg1 = g1w[wi];
            const uint wu1 = u1w[wi];
            const float4 g00 = q4f_quad(wg0, 0u);
            const float4 g01 = q4f_quad(wg0, 16u);
            const float4 u00 = q4f_quad(wu0, 0u);
            const float4 u01 = q4f_quad(wu0, 16u);
            const float4 g10 = q4f_quad(wg1, 0u);
            const float4 g11 = q4f_quad(wg1, 16u);
            const float4 u10 = q4f_quad(wu1, 0u);
            const float4 u11 = q4f_quad(wu1, 16u);
            const uint xoff = b * 32u + wi * 8u;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= live) break;
                device const float *xp = x + ulong(start + r) * input_cols + xoff;
                const float4 xa = *reinterpret_cast<device const float4 *>(xp);
                const float4 xb = *reinterpret_cast<device const float4 *>(xp + 4u);
                dg0[r] += g00.x * xa.x + g00.y * xa.y + g00.z * xa.z + g00.w * xa.w
                        + g01.x * xb.x + g01.y * xb.y + g01.z * xb.z + g01.w * xb.w;
                du0[r] += u00.x * xa.x + u00.y * xa.y + u00.z * xa.z + u00.w * xa.w
                        + u01.x * xb.x + u01.y * xb.y + u01.z * xb.z + u01.w * xb.w;
                dg1[r] += g10.x * xa.x + g10.y * xa.y + g10.z * xa.z + g10.w * xa.w
                        + g11.x * xb.x + g11.y * xb.y + g11.z * xb.z + g11.w * xb.w;
                du1[r] += u10.x * xa.x + u10.y * xa.y + u10.z * xa.z + u10.w * xa.w
                        + u11.x * xb.x + u11.y * xb.y + u11.z * xb.z + u11.w * xb.w;
            }
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r >= live) break;
            const float xs = xsums[ulong(start + r) * nblocks + b];
            gsum0[r] += dg0[r] * gs0 + gb0 * xs;
            usum0[r] += du0[r] * us0 + ub0 * xs;
            gsum1[r] += dg1[r] * gs1 + gb1 * xs;
            usum1[r] += du1[r] * us1 + ub1 * xs;
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        const float g0 = simd_sum(gsum0[r]);
        const float u0 = simd_sum(usum0[r]);
        const float g1 = simd_sum(gsum1[r]);
        const float u1 = simd_sum(usum1[r]);
        if (lane == 0u) {
            const uint prow = start + r;
            const ulong base = ulong(prow) * outcols + n0;
            act[base] = (g0 / (1.0f + exp(-g0))) * u0 * pw[prow];
            act[base + 1ul] = (g1 / (1.0f + exp(-g1))) * u1 * pw[prow];
        }
    }
}

kernel void moe_q4_gate_up_col_f(device const uint *gate_packed [[buffer(0)]],
                                 device const ushort *gate_scales [[buffer(1)]],
                                 device const ushort *gate_biases [[buffer(2)]],
                                 device const uint *up_packed [[buffer(3)]],
                                 device const ushort *up_scales [[buffer(4)]],
                                 device const ushort *up_biases [[buffer(5)]],
                                 device const float *x [[buffer(6)]],
                                 device const uint *padded [[buffer(7)]],
                                 device const uint *tiles [[buffer(8)]],
                                 device const float *pw [[buffer(9)]],
                                 device float *act [[buffer(10)]],
                                 device const uint *counts [[buffer(11)]],
                                 constant uint *p [[buffer(12)]],
                                 device const float *xsums [[buffer(13)]],
                                 uint flat [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint n0 = col_tile * 16u + warp * 2u;
    if (n0 >= p[1]) return;
    if (live == 1u) {
        moe_col_gate_up_run_f2<1>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                  up_biases, x, pw, act, xsums, p, expert, live, start, n0, lane);
    } else if (live == 2u) {
        moe_col_gate_up_run_f2<2>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                  up_biases, x, pw, act, xsums, p, expert, live, start, n0, lane);
    } else if (live <= 4u) {
        moe_col_gate_up_run_f2<4>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                  up_biases, x, pw, act, xsums, p, expert, live, start, n0, lane);
    } else if (live <= 8u) {
        moe_col_gate_up_run_f<8>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                 up_biases, x, pw, act, xsums, p, expert, live, start, n0, lane);
        moe_col_gate_up_run_f<8>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                 up_biases, x, pw, act, xsums, p, expert, live, start, n0 + 1u, lane);
    } else {
        moe_col_gate_up_run_f<16>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                  up_biases, x, pw, act, xsums, p, expert, live, start, n0, lane);
        moe_col_gate_up_run_f<16>(gate_packed, gate_scales, gate_biases, up_packed, up_scales,
                                  up_biases, x, pw, act, xsums, p, expert, live, start, n0 + 1u, lane);
    }
}

kernel void moe_q4_down_col4_f(device const uint *packed [[buffer(0)]],
                               device const ushort *scales [[buffer(1)]],
                               device const ushort *biases [[buffer(2)]],
                               device const float *x [[buffer(3)]],
                               device const uint *padded [[buffer(4)]],
                               device const uint *tiles [[buffer(5)]],
                               device const uint *counts [[buffer(6)]],
                               device float *out [[buffer(7)]],
                               constant uint *p [[buffer(8)]],
                               device const float *xsums [[buffer(9)]],
                               threadgroup float4 *stage [[threadgroup(0)]],
                               uint flat [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint hside = lane >> 4u;
    const uint sub = lane & 15u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint copy_rows = min(live, 8u);
    const uint total = copy_rows * 128u;
    for (uint i = tid; i < total; i += 256u) {
        const uint row = i >> 7u;
        const uint rem = i & 127u;
        const uint block = rem >> 3u;
        const uint chunk = rem & 7u;
        const float4 v = *reinterpret_cast<const device float4 *>(
            x + ulong(start + row) * 512u + block * 32u + chunk * 4u);
        stage[(row * 8u + chunk) * 16u + block] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base_col = col_tile * 64u + warp * 8u;
    const uint input_cols = 512u;
    const uint outcols = 2048u;
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    uint4 wv[4];
    float sc[4];
    float bi[4];
    #pragma unroll
    for (uint pair = 0u; pair < 4u; ++pair) {
        const uint col = base_col + pair * 2u + hside;
        const uint wrow = expert * outcols + col;
        wv[pair] = *reinterpret_cast<const device uint4 *>(packed + ulong(wrow) * words + sub * 4u);
        const uint grp = sub >> 1u;
        sc[pair] = bf16_value(scales[ulong(wrow) * groups + grp]);
        bi[pair] = bf16_value(biases[ulong(wrow) * groups + grp]);
    }
    float sums[4][8];
    #pragma unroll
    for (uint pair = 0u; pair < 4u; ++pair) {
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) sums[pair][r] = 0.0f;
    }
    #pragma unroll
    for (uint wi = 0u; wi < 4u; ++wi) {
        float4 f0[4];
        float4 f1[4];
        #pragma unroll
        for (uint pair = 0u; pair < 4u; ++pair) {
            const uint w = wi == 0u ? wv[pair].x : wi == 1u ? wv[pair].y : wi == 2u ? wv[pair].z : wv[pair].w;
            f0[pair] = q4f_quad(w, 0u);
            f1[pair] = q4f_quad(w, 16u);
        }
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r >= live) break;
            const float4 xa = stage[(r * 8u + 2u * wi) * 16u + sub];
            const float4 xb = stage[(r * 8u + 2u * wi + 1u) * 16u + sub];
            #pragma unroll
            for (uint pair = 0u; pair < 4u; ++pair) {
                sums[pair][r] += f0[pair].x * xa.x + f0[pair].y * xa.y + f0[pair].z * xa.z + f0[pair].w * xa.w
                               + f1[pair].x * xb.x + f1[pair].y * xb.y + f1[pair].z * xb.z + f1[pair].w * xb.w;
            }
        }
    }
    #pragma unroll
    for (uint pair = 0u; pair < 4u; ++pair) {
        const uint col = base_col + pair * 2u + hside;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r >= live) break;
            float total = sums[pair][r];
            total = fma(total, sc[pair], bi[pair] * xsums[ulong(start + r) * 16u + sub]);
            total += simd_shuffle_xor(total, 1u);
            total += simd_shuffle_xor(total, 2u);
            total += simd_shuffle_xor(total, 4u);
            total += simd_shuffle_xor(total, 8u);
            if (sub == 0u) {
                out[ulong(start + r) * outcols + col] = total;
            }
        }
    }
}

// Decodes one column of gate or up over the full input for up to R live rows.
template <uint R>
inline void moe_tree_gate_up_col_dot(device const uint *packed,
                                     device const ushort *scales,
                                     device const ushort *biases,
                                     device const half *x,
                                     constant uint *p,
                                     uint row, uint live, uint start,
                                     thread float (&sums)[R]) {
    const uint input_cols = p[0];
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    device const uint4 *wp = reinterpret_cast<device const uint4 *>(
        packed + ulong(row) * words);
    device const ushort *sp = scales + ulong(row) * groups;
    device const ushort *bp = biases + ulong(row) * groups;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) sums[r] = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
        const half2 sc2 = half2(half(bf16_value(sp[g])));
        const half2 bi2 = half2(half(bf16_value(bp[g])));
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            const uint block = g * 2u + h;
            const uint4 wv = wp[block];
            const uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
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
                const float2 f0 = float2(o0);
                const float2 f1 = float2(o1);
                const float2 f2 = float2(o2);
                const float2 f3 = float2(o3);
                const uint xoff = block * 32u + wi * 8u;
                #pragma unroll
                for (uint r = 0u; r < R; ++r) {
                    if (r >= live) break;
                    const uint4 xv = *reinterpret_cast<device const uint4 *>(
                        x + ulong(start + r) * input_cols + xoff);
                    const float2 x0 = float2(as_type<half2>(xv.x));
                    const float2 x1 = float2(as_type<half2>(xv.y));
                    const float2 x2 = float2(as_type<half2>(xv.z));
                    const float2 x3 = float2(as_type<half2>(xv.w));
                    sums[r] += f0.x * x0.x + f0.y * x0.y + f1.x * x1.x + f1.y * x1.y
                             + f2.x * x2.x + f2.y * x2.y + f3.x * x3.x + f3.y * x3.y;
                }
            }
        }
    }
}

template <uint R, bool ApplyPw>
inline void moe_tree_gate_up_col_chunk(device const uint *gate_packed,
                                       device const ushort *gate_scales,
                                       device const ushort *gate_biases,
                                       device const uint *up_packed,
                                       device const ushort *up_scales,
                                       device const ushort *up_biases,
                                       device const half *x, device const float *pw,
                                       device half *act, constant uint *p,
                                       uint expert, uint live, uint start, uint n0,
                                       uint lane, bool up, threadgroup float *gate_sh) {
    const uint outcols = p[1];
    const uint row = expert * outcols + n0;
    float sums[R];
    if (!up) {
        moe_tree_gate_up_col_dot<R>(gate_packed, gate_scales, gate_biases, x, p,
                                    row, live, start, sums);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r >= live) break;
            gate_sh[r * 32u + lane] = sums[r];
        }
    } else {
        moe_tree_gate_up_col_dot<R>(up_packed, up_scales, up_biases, x, p,
                                    row, live, start, sums);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up) {
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r >= live) break;
            const float g = gate_sh[r * 32u + lane];
            const float value = (g / (1.0f + exp(-g))) * sums[r];
            const float scaled = ApplyPw ? value * pw[start + r] : value;
            act[ulong(start + r) * outcols + n0] = half(scaled);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void moe_q4_gate_up_col_tree_col(device const uint *gate_packed [[buffer(0)]],
                                        device const ushort *gate_scales [[buffer(1)]],
                                        device const ushort *gate_biases [[buffer(2)]],
                                        device const uint *up_packed [[buffer(3)]],
                                        device const ushort *up_scales [[buffer(4)]],
                                        device const ushort *up_biases [[buffer(5)]],
                                        device half *x [[buffer(6)]],
                                        device const uint *padded [[buffer(7)]],
                                        device const uint *tiles [[buffer(8)]],
                                        device const float *pw [[buffer(9)]],
                                        device half *act [[buffer(10)]],
                                        device const uint *counts [[buffer(11)]],
                                        constant uint *p [[buffer(12)]],
                                        device const uint *sg_packed [[buffer(13)]],
                                        device const ushort *sg_scales [[buffer(14)]],
                                        device const ushort *sg_biases [[buffer(15)]],
                                        device const uint *su_packed [[buffer(16)]],
                                        device const ushort *su_scales [[buffer(17)]],
                                        device const ushort *su_biases [[buffer(18)]],
                                        device half *shared_x [[buffer(19)]],
                                        device half *shared_act [[buffer(20)]],
                                        device const uint *args [[buffer(21)]],
                                        uint flat [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float gate_sh[4u * 32u];
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint rows = p[5];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const bool up = warp == 1u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint n0 = col_tile * 32u + lane;
    if (n0 >= p[1]) return;
    if (tile_idx >= args[11]) {
        if (flat >= (args[11] + 1u) * xtiles) return;
        uint offset = 0u;
        while (offset < rows) {
            const uint live = min(4u, rows - offset);
            if (live == 1u) {
                moe_tree_gate_up_col_chunk<1, false>(sg_packed, sg_scales, sg_biases,
                    su_packed, su_scales, su_biases, shared_x, pw, shared_act, p,
                    0u, 1u, offset, n0, lane, up, gate_sh);
            } else if (live == 2u) {
                moe_tree_gate_up_col_chunk<2, false>(sg_packed, sg_scales, sg_biases,
                    su_packed, su_scales, su_biases, shared_x, pw, shared_act, p,
                    0u, 2u, offset, n0, lane, up, gate_sh);
            } else {
                moe_tree_gate_up_col_chunk<4, false>(sg_packed, sg_scales, sg_biases,
                    su_packed, su_scales, su_biases, shared_x, pw, shared_act, p,
                    0u, live, offset, n0, lane, up, gate_sh);
            }
            offset += 4u;
        }
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    if (live == 1u) {
        moe_tree_gate_up_col_chunk<1, true>(gate_packed, gate_scales, gate_biases,
            up_packed, up_scales, up_biases, x, pw, act, p,
            expert, 1u, start, n0, lane, up, gate_sh);
    } else if (live == 2u) {
        moe_tree_gate_up_col_chunk<2, true>(gate_packed, gate_scales, gate_biases,
            up_packed, up_scales, up_biases, x, pw, act, p,
            expert, 2u, start, n0, lane, up, gate_sh);
    } else {
        moe_tree_gate_up_col_chunk<4, true>(gate_packed, gate_scales, gate_biases,
            up_packed, up_scales, up_biases, x, pw, act, p,
            expert, live, start, n0, lane, up, gate_sh);
    }
}

template <uint R>
inline void moe_tree_down_col_dot(device const uint *packed,
                                  device const ushort *scales,
                                  device const ushort *biases,
                                  device const half *x,
                                  constant uint *p,
                                  uint row, uint live, uint start, uint col,
                                  thread float (&sums)[R]) {
    const uint input_cols = p[0];
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    device const uint4 *wp = reinterpret_cast<device const uint4 *>(
        packed + ulong(row) * words);
    device const ushort *sp = scales + ulong(row) * groups;
    device const ushort *bp = biases + ulong(row) * groups;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) sums[r] = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
        const half2 sc2 = half2(half(bf16_value(sp[g])));
        const half2 bi2 = half2(half(bf16_value(bp[g])));
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            const uint block = g * 2u + h;
            const uint4 wv = wp[block];
            const uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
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
                const float2 f0 = float2(o0);
                const float2 f1 = float2(o1);
                const float2 f2 = float2(o2);
                const float2 f3 = float2(o3);
                const uint xoff = block * 32u + wi * 8u;
                #pragma unroll
                for (uint r = 0u; r < R; ++r) {
                    if (r >= live) break;
                    const uint4 xv = *reinterpret_cast<device const uint4 *>(
                        x + ulong(start + r) * input_cols + xoff);
                    const float2 x0 = float2(as_type<half2>(xv.x));
                    const float2 x1 = float2(as_type<half2>(xv.y));
                    const float2 x2 = float2(as_type<half2>(xv.z));
                    const float2 x3 = float2(as_type<half2>(xv.w));
                    sums[r] += f0.x * x0.x + f0.y * x0.y + f1.x * x1.x + f1.y * x1.y
                             + f2.x * x2.x + f2.y * x2.y + f3.x * x3.x + f3.y * x3.y;
                }
            }
        }
    }
}

template <uint R>
inline void moe_tree_down_col_chunk(device const uint *packed,
                                    device const ushort *scales,
                                    device const ushort *biases,
                                    device const half *x, device float *out,
                                    constant uint *p, uint expert, uint live,
                                    uint start, uint col) {
    const uint outcols = p[1];
    const uint row = expert * outcols + col;
    float sums[R];
    moe_tree_down_col_dot<R>(packed, scales, biases, x, p, row, live, start, col, sums);
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        out[ulong(start + r) * outcols + col] = sums[r];
    }
}

kernel void moe_q4_down_col4_tree_col(device const uint *packed [[buffer(0)]],
                                      device const ushort *scales [[buffer(1)]],
                                      device const ushort *biases [[buffer(2)]],
                                      device half *x [[buffer(3)]],
                                      device const uint *padded [[buffer(4)]],
                                      device const uint *tiles [[buffer(5)]],
                                      device const uint *counts [[buffer(6)]],
                                      device float *out [[buffer(7)]],
                                      constant uint *p [[buffer(8)]],
                                      device const uint *sd_packed [[buffer(9)]],
                                      device const ushort *sd_scales [[buffer(10)]],
                                      device const ushort *sd_biases [[buffer(11)]],
                                      device half *shared_x [[buffer(12)]],
                                      device float *shared_out [[buffer(13)]],
                                      device const uint *args [[buffer(14)]],
                                      uint flat [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint rows = p[5];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint col = col_tile * 64u + warp * 32u + lane;
    if (col >= p[1]) return;
    if (tile_idx >= args[11]) {
        if (flat >= (args[11] + 1u) * xtiles) return;
        uint offset = 0u;
        while (offset < rows) {
            const uint live = min(4u, rows - offset);
            if (live == 1u) {
                moe_tree_down_col_chunk<1>(sd_packed, sd_scales, sd_biases, shared_x,
                                           shared_out, p, 0u, 1u, offset, col);
            } else if (live == 2u) {
                moe_tree_down_col_chunk<2>(sd_packed, sd_scales, sd_biases, shared_x,
                                           shared_out, p, 0u, 2u, offset, col);
            } else {
                moe_tree_down_col_chunk<4>(sd_packed, sd_scales, sd_biases, shared_x,
                                           shared_out, p, 0u, live, offset, col);
            }
            offset += 4u;
        }
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    if (live == 1u) {
        moe_tree_down_col_chunk<1>(packed, scales, biases, x, out, p, expert, 1u, start, col);
    } else if (live == 2u) {
        moe_tree_down_col_chunk<2>(packed, scales, biases, x, out, p, expert, 2u, start, col);
    } else {
        moe_tree_down_col_chunk<4>(packed, scales, biases, x, out, p, expert, live, start, col);
    }
}

// Tiled 4-bit routed experts: packed planes are [64-row tile][32-input group][64 rows][16 B],
// meta planes [64-row tile][64-input unit][64 rows][scale bf16, bias bf16].
template <uint R>
inline void moe_tiled_col_dot(device const uint *packed, device const uint *meta,
                              device const half *x, constant uint *p,
                              uint expert, uint live, uint start, uint column,
                              thread float (&sums)[R]) {
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint row = expert * outcols + column;
    const uint tile = row >> 6u;
    const uint plane_row = row & 63u;
    const uint groups = input_cols >> 5u;
    const uint units = groups >> 1u;
    device const uchar *wp = reinterpret_cast<device const uchar *>(packed) +
        ulong((ulong(tile) * groups) * 64ul + plane_row) * 16ul;
    device const uchar *mp = reinterpret_cast<device const uchar *>(meta) +
        ulong((ulong(tile) * units) * 64ul + plane_row) * 4ul;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) sums[r] = 0.0f;
    uint pair = *reinterpret_cast<device const uint *>(mp);
    uint4 wv = *reinterpret_cast<device const uint4 *>(wp);
    for (uint g = 0u; g < groups; ++g) {
        if ((g & 1u) != 0u) {
            pair = *reinterpret_cast<device const uint *>(mp + ulong(g >> 1u) * 64ul * 4ul);
        }
        const half2 sc2 = half2(half(bf16_value(ushort(pair & 0xFFFFu))));
        const half2 bi2 = half2(half(bf16_value(ushort(pair >> 16u))));
        uint4 next_wv = wv;
        uint next_pair = pair;
        if (g + 1u < groups) {
            next_wv = *reinterpret_cast<device const uint4 *>(wp + ulong(g + 1u) * 64ul * 16ul);
            if (((g + 1u) & 1u) == 0u) {
                next_pair = *reinterpret_cast<device const uint *>(mp + ulong((g + 1u) >> 1u) * 64ul * 4ul);
            }
        }
        const uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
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
            const float2 f0 = float2(o0);
            const float2 f1 = float2(o1);
            const float2 f2 = float2(o2);
            const float2 f3 = float2(o3);
            const uint xoff = g * 32u + wi * 8u;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= live) break;
                const uint4 xv = *reinterpret_cast<device const uint4 *>(
                    x + ulong(start + r) * input_cols + xoff);
                const float2 x0 = float2(as_type<half2>(xv.x));
                const float2 x1 = float2(as_type<half2>(xv.y));
                const float2 x2 = float2(as_type<half2>(xv.z));
                const float2 x3 = float2(as_type<half2>(xv.w));
                sums[r] += f0.x * x0.x + f0.y * x0.y + f1.x * x1.x + f1.y * x1.y
                         + f2.x * x2.x + f2.y * x2.y + f3.x * x3.x + f3.y * x3.y;
            }
        }
        wv = next_wv;
        pair = next_pair;
    }
}

template <uint R, bool ApplyPw>
inline void moe_tiled_gate_up_chunk(device const uint *gate_packed, device const uint *gate_meta,
                                    device const uint *up_packed, device const uint *up_meta,
                                    device const half *x, device const float *pw, device half *act,
                                    constant uint *p, uint expert, uint live, uint start,
                                    uint n0, uint lane, bool up, threadgroup float *gate_sh) {
    float sums[R];
    if (!up) {
        moe_tiled_col_dot<R>(gate_packed, gate_meta, x, p, expert, live, start, n0, sums);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r >= live) break;
            gate_sh[r * 32u + lane] = sums[r];
        }
    } else {
        moe_tiled_col_dot<R>(up_packed, up_meta, x, p, expert, live, start, n0, sums);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up) {
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r >= live) break;
            const float g = gate_sh[r * 32u + lane];
            const float value = (g / (1.0f + exp(-g))) * sums[r];
            const float scaled = ApplyPw ? value * pw[start + r] : value;
            act[ulong(start + r) * p[1] + n0] = half(scaled);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void moe_q4_gate_up_tiled_tree(device const uint *gate_packed [[buffer(0)]],
                                      device const uint *gate_meta [[buffer(1)]],
                                      device const uint *up_packed [[buffer(2)]],
                                      device const uint *up_meta [[buffer(3)]],
                                      device half *x [[buffer(4)]],
                                      device const uint *padded [[buffer(5)]],
                                      device const uint *tiles [[buffer(6)]],
                                      device const float *pw [[buffer(7)]],
                                      device half *act [[buffer(8)]],
                                      device const uint *counts [[buffer(9)]],
                                      constant uint *p [[buffer(10)]],
                                      device const uint *sg_packed [[buffer(11)]],
                                      device const uint *sg_meta [[buffer(12)]],
                                      device const uint *su_packed [[buffer(13)]],
                                      device const uint *su_meta [[buffer(14)]],
                                      device half *shared_x [[buffer(15)]],
                                      device half *shared_act [[buffer(16)]],
                                      device const uint *args [[buffer(17)]],
                                      uint flat [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float gate_sh[4u * 32u];
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint rows = p[5];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const bool up = warp == 1u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint n0 = col_tile * 32u + lane;
    if (n0 >= p[1]) return;
    if (tile_idx >= args[11]) {
        if (flat >= (args[11] + 1u) * xtiles) return;
        uint offset = 0u;
        while (offset < rows) {
            const uint live = min(4u, rows - offset);
            if (live == 1u) {
                moe_tiled_gate_up_chunk<1, false>(sg_packed, sg_meta, su_packed, su_meta,
                    shared_x, pw, shared_act, p, 0u, 1u, offset, n0, lane, up, gate_sh);
            } else if (live == 2u) {
                moe_tiled_gate_up_chunk<2, false>(sg_packed, sg_meta, su_packed, su_meta,
                    shared_x, pw, shared_act, p, 0u, 2u, offset, n0, lane, up, gate_sh);
            } else {
                moe_tiled_gate_up_chunk<4, false>(sg_packed, sg_meta, su_packed, su_meta,
                    shared_x, pw, shared_act, p, 0u, live, offset, n0, lane, up, gate_sh);
            }
            offset += 4u;
        }
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    if (live == 1u) {
        moe_tiled_gate_up_chunk<1, true>(gate_packed, gate_meta, up_packed, up_meta,
            x, pw, act, p, expert, 1u, start, n0, lane, up, gate_sh);
    } else if (live == 2u) {
        moe_tiled_gate_up_chunk<2, true>(gate_packed, gate_meta, up_packed, up_meta,
            x, pw, act, p, expert, 2u, start, n0, lane, up, gate_sh);
    } else {
        moe_tiled_gate_up_chunk<4, true>(gate_packed, gate_meta, up_packed, up_meta,
            x, pw, act, p, expert, live, start, n0, lane, up, gate_sh);
    }
}

template <uint R>
inline void moe_tiled_down_chunk(device const uint *packed, device const uint *meta,
                                 device const half *x, device float *out, constant uint *p,
                                 uint expert, uint live, uint start, uint col) {
    float sums[R];
    moe_tiled_col_dot<R>(packed, meta, x, p, expert, live, start, col, sums);
    const uint outcols = p[1];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        out[ulong(start + r) * outcols + col] = sums[r];
    }
}

kernel void moe_q4_down_tiled_tree(device const uint *packed [[buffer(0)]],
                                   device const uint *meta [[buffer(1)]],
                                   device half *x [[buffer(2)]],
                                   device const uint *padded [[buffer(3)]],
                                   device const uint *tiles [[buffer(4)]],
                                   device const uint *counts [[buffer(5)]],
                                   device float *out [[buffer(6)]],
                                   constant uint *p [[buffer(7)]],
                                   device const uint *sd_packed [[buffer(8)]],
                                   device const uint *sd_meta [[buffer(9)]],
                                   device half *shared_x [[buffer(10)]],
                                   device float *shared_out [[buffer(11)]],
                                   device const uint *args [[buffer(12)]],
                                   uint flat [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint rows = p[5];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint col = col_tile * 64u + warp * 32u + lane;
    if (col >= p[1]) return;
    if (tile_idx >= args[11]) {
        if (flat >= (args[11] + 1u) * xtiles) return;
        uint offset = 0u;
        while (offset < rows) {
            const uint live = min(4u, rows - offset);
            if (live == 1u) {
                moe_tiled_down_chunk<1>(sd_packed, sd_meta, shared_x, shared_out, p, 0u, 1u, offset, col);
            } else if (live == 2u) {
                moe_tiled_down_chunk<2>(sd_packed, sd_meta, shared_x, shared_out, p, 0u, 2u, offset, col);
            } else {
                moe_tiled_down_chunk<4>(sd_packed, sd_meta, shared_x, shared_out, p, 0u, live, offset, col);
            }
            offset += 4u;
        }
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    if (live == 1u) {
        moe_tiled_down_chunk<1>(packed, meta, x, out, p, expert, 1u, start, col);
    } else if (live == 2u) {
        moe_tiled_down_chunk<2>(packed, meta, x, out, p, expert, 2u, start, col);
    } else {
        moe_tiled_down_chunk<4>(packed, meta, x, out, p, expert, live, start, col);
    }
}

// Stages half activations into a block-transposed shared layout so each warp
// reads a 16-byte chunk per lane without bank conflicts.
inline void moe_tree_stage_t(threadgroup uint4 *xs, device const half *x,
                             uint start, uint live, uint hidden, uint tid, uint threads) {
    const uint chunks_row = hidden >> 4u;
    const uint blocks = chunks_row >> 2u;
    const uint total = live * chunks_row;
    device const uint4 *src = reinterpret_cast<device const uint4 *>(x);
    for (uint v = tid; v < total; v += threads) {
        const uint r = v / chunks_row;
        const uint within = v - r * chunks_row;
        const uint block = within >> 2u;
        const uint wi = within & 3u;
        const uint dst = r * chunks_row + wi * blocks + block;
        xs[dst] = src[ulong(start + r) * chunks_row + within];
    }
}

inline void moe_gate_up3_block(uint4 gwv, uint4 uwv, ushort gs, ushort gb, ushort us, ushort ub,
                               threadgroup const uint4 *xs, uint chunks_row, uint blocks,
                               uint block, uint live, uint r_count, float *gsum, float *usum) {
    const half2 gsc2 = half2(half(bf16_value(gs)));
    const half2 gbi2 = half2(half(bf16_value(gb)));
    const half2 usc2 = half2(half(bf16_value(us)));
    const half2 ubi2 = half2(half(bf16_value(ub)));
    const uint gws[4] = {gwv.x, gwv.y, gwv.z, gwv.w};
    const uint uws[4] = {uwv.x, uwv.y, uwv.z, uwv.w};
    #pragma unroll
    for (uint wi = 0u; wi < 4u; ++wi) {
        const uint g = gws[wi];
        const uint pg0 = (g & 0xFu) | ((g & 0xF0u) << 12u);
        const uint pg1 = ((g >> 8u) & 0xFu) | (((g >> 8u) & 0xF0u) << 12u);
        const uint pg2 = ((g >> 16u) & 0xFu) | (((g >> 16u) & 0xF0u) << 12u);
        const uint pg3 = ((g >> 24u) & 0xFu) | (((g >> 24u) & 0xF0u) << 12u);
        const half2 go0 = fma(as_type<half2>(pg0 | 0x64006400u) - half2(1024.0h), gsc2, gbi2);
        const half2 go1 = fma(as_type<half2>(pg1 | 0x64006400u) - half2(1024.0h), gsc2, gbi2);
        const half2 go2 = fma(as_type<half2>(pg2 | 0x64006400u) - half2(1024.0h), gsc2, gbi2);
        const half2 go3 = fma(as_type<half2>(pg3 | 0x64006400u) - half2(1024.0h), gsc2, gbi2);
        const uint u = uws[wi];
        const uint pu0 = (u & 0xFu) | ((u & 0xF0u) << 12u);
        const uint pu1 = ((u >> 8u) & 0xFu) | (((u >> 8u) & 0xF0u) << 12u);
        const uint pu2 = ((u >> 16u) & 0xFu) | (((u >> 16u) & 0xF0u) << 12u);
        const uint pu3 = ((u >> 24u) & 0xFu) | (((u >> 24u) & 0xF0u) << 12u);
        const half2 uo0 = fma(as_type<half2>(pu0 | 0x64006400u) - half2(1024.0h), usc2, ubi2);
        const half2 uo1 = fma(as_type<half2>(pu1 | 0x64006400u) - half2(1024.0h), usc2, ubi2);
        const half2 uo2 = fma(as_type<half2>(pu2 | 0x64006400u) - half2(1024.0h), usc2, ubi2);
        const half2 uo3 = fma(as_type<half2>(pu3 | 0x64006400u) - half2(1024.0h), usc2, ubi2);
        const float2 g0 = float2(go0);
        const float2 g1 = float2(go1);
        const float2 g2 = float2(go2);
        const float2 g3 = float2(go3);
        const float2 u0 = float2(uo0);
        const float2 u1 = float2(uo1);
        const float2 u2 = float2(uo2);
        const float2 u3 = float2(uo3);
        #pragma unroll
        for (uint r = 0u; r < r_count; ++r) {
            if (r >= live) break;
            const uint4 xc = xs[r * chunks_row + wi * blocks + block];
            const float2 x0 = float2(as_type<half2>(xc.x));
            const float2 x1 = float2(as_type<half2>(xc.y));
            const float2 x2 = float2(as_type<half2>(xc.z));
            const float2 x3 = float2(as_type<half2>(xc.w));
            gsum[r] += g0.x * x0.x + g0.y * x0.y + g1.x * x1.x + g1.y * x1.y
                     + g2.x * x2.x + g2.y * x2.y + g3.x * x3.x + g3.y * x3.y;
            usum[r] += u0.x * x0.x + u0.y * x0.y + u1.x * x1.x + u1.y * x1.y
                     + u2.x * x2.x + u2.y * x2.y + u3.x * x3.x + u3.y * x3.y;
        }
    }
}

template <uint R, bool ApplyPw>
inline void moe_gate_up3_chunk(device const uint *gate_packed, device const ushort *gate_scales,
                               device const ushort *gate_biases, device const uint *up_packed,
                               device const ushort *up_scales, device const ushort *up_biases,
                               device const half *x, device const float *pw, device half *act,
                               constant uint *p, uint expert, uint live, uint start, uint col,
                               uint lane, uint tid, threadgroup uint4 *xs) {
    const uint hidden = p[0];
    const uint outcols = p[1];
    const uint chunks_row = hidden >> 4u;
    const uint blocks = chunks_row >> 2u;
    moe_tree_stage_t(xs, x, start, live, hidden, tid, 256u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint words = hidden >> 3u;
    const uint groups = hidden >> 6u;
    const uint wrow = expert * outcols + col;
    device const uint4 *gp = reinterpret_cast<device const uint4 *>(gate_packed + ulong(wrow) * words);
    device const uint4 *up = reinterpret_cast<device const uint4 *>(up_packed + ulong(wrow) * words);
    const device ushort *gsc = gate_scales + ulong(wrow) * groups;
    const device ushort *gbi = gate_biases + ulong(wrow) * groups;
    const device ushort *usc = up_scales + ulong(wrow) * groups;
    const device ushort *ubi = up_biases + ulong(wrow) * groups;
    uint4 gwv[2];
    uint4 uwv[2];
    ushort gs[2], gb[2], us[2], ub[2];
    #pragma unroll
    for (uint bb = 0u; bb < 2u; ++bb) {
        const uint block = lane + bb * 32u;
        gwv[bb] = gp[block];
        uwv[bb] = up[block];
        const uint grp = block >> 1u;
        gs[bb] = gsc[grp];
        gb[bb] = gbi[grp];
        us[bb] = usc[grp];
        ub[bb] = ubi[grp];
    }
    float gsum[R];
    float usum[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) { gsum[r] = 0.0f; usum[r] = 0.0f; }
    #pragma unroll
    for (uint bb = 0u; bb < 2u; ++bb) {
        const uint block = lane + bb * 32u;
        moe_gate_up3_block(gwv[bb], uwv[bb], gs[bb], gb[bb], us[bb], ub[bb],
            xs, chunks_row, blocks, block, live, R, gsum, usum);
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        const float g = simd_sum(gsum[r]);
        const float u = simd_sum(usum[r]);
        if (lane == 0u) {
            const float raw = (g / (1.0f + exp(-g))) * u;
            const float value = ApplyPw ? raw * pw[start + r] : raw;
            act[ulong(start + r) * outcols + col] = half(value);
        }
    }
}

kernel void moe_q4_gate_up_col_smem3_tree4(device const uint *gate_packed [[buffer(0)]],
                                         device const ushort *gate_scales [[buffer(1)]],
                                         device const ushort *gate_biases [[buffer(2)]],
                                         device const uint *up_packed [[buffer(3)]],
                                         device const ushort *up_scales [[buffer(4)]],
                                         device const ushort *up_biases [[buffer(5)]],
                                         device half *x [[buffer(6)]],
                                         device const uint *padded [[buffer(7)]],
                                         device const uint *tiles [[buffer(8)]],
                                         device const float *pw [[buffer(9)]],
                                         device half *act [[buffer(10)]],
                                         device const uint *counts [[buffer(11)]],
                                         constant uint *p [[buffer(12)]],
                                         device const uint *sg_packed [[buffer(13)]],
                                         device const ushort *sg_scales [[buffer(14)]],
                                         device const ushort *sg_biases [[buffer(15)]],
                                         device const uint *su_packed [[buffer(16)]],
                                         device const ushort *su_scales [[buffer(17)]],
                                         device const ushort *su_biases [[buffer(18)]],
                                         device half *shared_x [[buffer(19)]],
                                         device half *shared_act [[buffer(20)]],
                                         device const uint *args [[buffer(21)]],
                                         threadgroup uint4 *xs [[threadgroup(0)]],
                                         uint flat [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint col = col_tile * 8u + warp;
    if (col >= p[1]) return;
    if (tile_idx >= args[11]) {
        if (flat >= (args[11] + 1u) * xtiles) return;
        const uint rows = p[5];
        uint offset = 0u;
        while (offset < rows) {
            const uint live = min(4u, rows - offset);
            if (live == 1u) {
                moe_gate_up3_chunk<1, false>(sg_packed, sg_scales, sg_biases, su_packed, su_scales, su_biases,
                    shared_x, pw, shared_act, p, 0u, 1u, offset, col, lane, tid, xs);
            } else if (live == 2u) {
                moe_gate_up3_chunk<2, false>(sg_packed, sg_scales, sg_biases, su_packed, su_scales, su_biases,
                    shared_x, pw, shared_act, p, 0u, 2u, offset, col, lane, tid, xs);
            } else {
                moe_gate_up3_chunk<4, false>(sg_packed, sg_scales, sg_biases, su_packed, su_scales, su_biases,
                    shared_x, pw, shared_act, p, 0u, live, offset, col, lane, tid, xs);
            }
            offset += 4u;
            if (offset < rows) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    if (live == 1u) {
        moe_gate_up3_chunk<1, true>(gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases,
            x, pw, act, p, expert, 1u, start, col, lane, tid, xs);
    } else if (live == 2u) {
        moe_gate_up3_chunk<2, true>(gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases,
            x, pw, act, p, expert, 2u, start, col, lane, tid, xs);
    } else {
        moe_gate_up3_chunk<4, true>(gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases,
            x, pw, act, p, expert, live, start, col, lane, tid, xs);
    }
}

template <uint R>
inline void moe_down3_chunk(device const uint *packed, device const ushort *scales,
                            device const ushort *biases, device const half *x,
                            device float *out, constant uint *p, uint expert,
                            uint live, uint start, uint col, uint lane_lo,
                            uint tid, threadgroup uint4 *xs) {
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint chunks_row = input_cols >> 4u;
    const uint blocks = chunks_row >> 2u;
    moe_tree_stage_t(xs, x, start, live, input_cols, tid, 256u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint words = input_cols >> 3u;
    const uint groups = input_cols >> 6u;
    const uint wrow = expert * outcols + col;
    device const uint4 *wp = reinterpret_cast<device const uint4 *>(packed + ulong(wrow) * words);
    const device ushort *sp = scales + ulong(wrow) * groups;
    const device ushort *bp = biases + ulong(wrow) * groups;
    uint4 wvs[4];
    ushort scs[4];
    ushort bis[4];
    #pragma unroll
    for (uint bj = 0u; bj < 4u; ++bj) {
        const uint block = lane_lo + bj * 4u;
        wvs[bj] = wp[block];
        const uint grp = block >> 1u;
        scs[bj] = sp[grp];
        bis[bj] = bp[grp];
    }
    float sums[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) sums[r] = 0.0f;
    #pragma unroll
    for (uint bj = 0u; bj < 4u; ++bj) {
        const uint block = lane_lo + bj * 4u;
        const half sc = half(bf16_value(scs[bj]));
        const half bi = half(bf16_value(bis[bj]));
        const half2 sc2 = half2(sc);
        const half2 bi2 = half2(bi);
        const uint4 wv = wvs[bj];
        const uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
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
            const float2 f0 = float2(o0);
            const float2 f1 = float2(o1);
            const float2 f2 = float2(o2);
            const float2 f3 = float2(o3);
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= live) break;
                const uint4 xc = xs[r * chunks_row + wi * blocks + block];
                const float2 x0 = float2(as_type<half2>(xc.x));
                const float2 x1 = float2(as_type<half2>(xc.y));
                const float2 x2 = float2(as_type<half2>(xc.z));
                const float2 x3 = float2(as_type<half2>(xc.w));
                sums[r] += f0.x * x0.x + f0.y * x0.y + f1.x * x1.x + f1.y * x1.y
                         + f2.x * x2.x + f2.y * x2.y + f3.x * x3.x + f3.y * x3.y;
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        float total = sums[r];
        total += simd_shuffle_xor(total, 2u);
        total += simd_shuffle_xor(total, 1u);
        if (lane_lo == 0u) {
            out[ulong(start + r) * outcols + col] = total;
        }
    }
}

kernel void moe_q4_down_col4_smem3_tree4(device const uint *packed [[buffer(0)]],
                                      device const ushort *scales [[buffer(1)]],
                                      device const ushort *biases [[buffer(2)]],
                                      device half *x [[buffer(3)]],
                                      device const uint *padded [[buffer(4)]],
                                      device const uint *tiles [[buffer(5)]],
                                      device const uint *counts [[buffer(6)]],
                                      device float *out [[buffer(7)]],
                                      constant uint *p [[buffer(8)]],
                                      device const uint *sd_packed [[buffer(9)]],
                                      device const ushort *sd_scales [[buffer(10)]],
                                      device const ushort *sd_biases [[buffer(11)]],
                                      device half *shared_x [[buffer(12)]],
                                      device float *shared_out [[buffer(13)]],
                                      device const uint *args [[buffer(14)]],
                                      threadgroup uint4 *xs [[threadgroup(0)]],
                                      uint flat [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint rows = p[5];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint lane_lo = lane & 3u;
    const uint col_in_warp = lane >> 2u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint col = col_tile * 64u + warp * 8u + col_in_warp;
    if (col >= p[1]) return;
    if (tile_idx >= args[11]) {
        if (flat >= (args[11] + 1u) * xtiles) return;
        uint offset = 0u;
        while (offset < rows) {
            const uint live = min(4u, rows - offset);
            if (live == 1u) {
                moe_down3_chunk<1>(sd_packed, sd_scales, sd_biases, shared_x, shared_out, p,
                    0u, 1u, offset, col, lane_lo, tid, xs);
            } else if (live == 2u) {
                moe_down3_chunk<2>(sd_packed, sd_scales, sd_biases, shared_x, shared_out, p,
                    0u, 2u, offset, col, lane_lo, tid, xs);
            } else {
                moe_down3_chunk<4>(sd_packed, sd_scales, sd_biases, shared_x, shared_out, p,
                    0u, live, offset, col, lane_lo, tid, xs);
            }
            offset += 4u;
            if (offset < rows) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    if (live == 1u) {
        moe_down3_chunk<1>(packed, scales, biases, x, out, p, expert, 1u, start, col, lane_lo, tid, xs);
    } else if (live == 2u) {
        moe_down3_chunk<2>(packed, scales, biases, x, out, p, expert, 2u, start, col, lane_lo, tid, xs);
    } else {
        moe_down3_chunk<4>(packed, scales, biases, x, out, p, expert, live, start, col, lane_lo, tid, xs);
    }
}

// Temporary bandwidth probe for the tree gate/up access pattern.
kernel void moe_q4_gate_up_bw_tree4(device const uint *gate_packed [[buffer(0)]],
                                    device const ushort *gate_scales [[buffer(1)]],
                                    device const ushort *gate_biases [[buffer(2)]],
                                    device const uint *up_packed [[buffer(3)]],
                                    device const ushort *up_scales [[buffer(4)]],
                                    device const ushort *up_biases [[buffer(5)]],
                                    device half *x [[buffer(6)]],
                                    device const uint *padded [[buffer(7)]],
                                    device const uint *tiles [[buffer(8)]],
                                    device const float *pw [[buffer(9)]],
                                    device half *act [[buffer(10)]],
                                    device const uint *counts [[buffer(11)]],
                                    constant uint *p [[buffer(12)]],
                                    device const uint *sg_packed [[buffer(13)]],
                                    device const ushort *sg_scales [[buffer(14)]],
                                    device const ushort *sg_biases [[buffer(15)]],
                                    device const uint *su_packed [[buffer(16)]],
                                    device const ushort *su_scales [[buffer(17)]],
                                    device const ushort *su_biases [[buffer(18)]],
                                    device half *shared_x [[buffer(19)]],
                                    device half *shared_act [[buffer(20)]],
                                    device const uint *args [[buffer(21)]],
                                    uint flat [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    uint expert = 0u;
    uint live = 1u;
    uint start = 0u;
    bool shared_tile = false;
    if (tile_idx >= args[11]) {
        if (flat >= (args[11] + 1u) * xtiles) return;
        shared_tile = true;
    } else {
        const uint tile = tiles[tile_idx];
        expert = tile & 255u;
        const uint row0 = tile >> 8u;
        const uint count = counts[expert];
        if (expert >= experts || row0 >= count) return;
        live = min(pad, count - row0);
        start = padded[expert] + row0;
    }
    const uint col = col_tile * 8u + warp;
    const uint hidden = p[0];
    const uint outcols = p[1];
    const uint words = hidden >> 3u;
    const uint wrow = expert * outcols + col;
    device const uint4 *gp = reinterpret_cast<device const uint4 *>(
        (shared_tile ? sg_packed : gate_packed) + ulong(wrow) * words);
    device const uint4 *up = reinterpret_cast<device const uint4 *>(
        (shared_tile ? su_packed : up_packed) + ulong(wrow) * words);
    uint acc = 0u;
    for (uint block = lane; block < (hidden >> 5u); block += 32u) {
        const uint4 a = gp[block];
        const uint4 b = up[block];
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w;
    }
    if (acc == 0xDEADBEEFu) act[start * outcols + col] = half(live);
}

// Dequantizes one pair-word group chunk into natural half order.
inline void dequant_q4_pairs(Q4Raw raw, threadgroup half *dst) {
    const float sc = bf16_value(raw.s);
    const float bi = bf16_value(raw.b);
    const float2 sc2 = float2(sc);
    const float2 adj2 = float2(bi - 1024.0f * sc);
    const uint ws[4] = {raw.w.x, raw.w.y, raw.w.z, raw.w.w};
    #pragma unroll
    for (uint wi = 0u; wi < 4u; ++wi) {
        const uint w = ws[wi];
        const float2 c0 = float2(as_type<half2>((w & 0x000F000Fu) | 0x64006400u));
        const float2 c1 = float2(as_type<half2>(((w >> 4u) & 0x000F000Fu) | 0x64006400u));
        const float2 c2 = float2(as_type<half2>(((w >> 8u) & 0x000F000Fu) | 0x64006400u));
        const float2 c3 = float2(as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u));
        const float2 f0 = fma(c0, sc2, adj2);
        const float2 f1 = fma(c1, sc2, adj2);
        const float2 f2 = fma(c2, sc2, adj2);
        const float2 f3 = fma(c3, sc2, adj2);
        *reinterpret_cast<threadgroup uint4 *>(dst + wi * 8u) =
            uint4(as_type<uint>(half2(f0)), as_type<uint>(half2(f1)),
                  as_type<uint>(half2(f2)), as_type<uint>(half2(f3)));
    }
}

// Natural-order expert planes: [64-row tile][32-input group][64 rows][16 B],
// meta [64-row tile][64-input unit][64 rows][bf16 scale, bf16 bias].
struct Q4Tiled {
    device const uint4 *plane;
    device const uint *meta;
    uint groups;
    uint units;
    uint tile;
    uint row_in;
};

// Runs one M-row simdgroup tile of gate or up over natural tiled weights.
template <uint R>
__attribute__((noinline)) void moe_tiled_gate_up_run(device const uint4 *plane_sel, device const uint *meta_sel,
                                  device half *x, device const float *pw, device half *act,
                                  uint input_cols, uint outcols, uint row_base,
                                  uint live, uint start, uint n0, uint sg, uint lane,
                                  bool use_pw, threadgroup half *mystage,
                                  threadgroup float *gate_buf) {
    const uint steps = input_cols >> 5u;
    const uint units = input_cols >> 6u;
    const uint row = row_base + n0 + lane;
    Q4Tiled q;
    q.plane = plane_sel;
    q.meta = meta_sel;
    q.groups = steps;
    q.units = units;
    q.tile = row >> 6u;
    q.row_in = row & 63u;
    const ulong wbase = ulong(q.tile) * steps * 64ul + q.row_in;
    const ulong mbase = ulong(q.tile) * units * 64ul + q.row_in;
    Q4Raw cur;
    cur.w = q.plane[wbase];
    const uint mt0 = q.meta[mbase];
    cur.s = ushort(mt0 & 0xFFFFu);
    cur.b = ushort(mt0 >> 16u);
    Q4Raw ahead = cur;
    if (1u < steps) {
        ahead.w = q.plane[wbase + 64ul];
    }
    dequant_q4_pairs(cur, mystage + lane * 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(R, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto at = tensor(x + ulong(start) * input_cols,
                     dextents<int, 2>{int(input_cols), int(R)},
                     array<int, 2>{1, int(input_cols)});
    auto a_first = at.slice<32, int(R)>(0, 0);
    auto bt_first = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage, dextents<int, 2>{32, 32},
                           array<int, 2>{1, 32}).slice<32, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        Q4Raw next = ahead;
        const uint ns2 = t + 2u;
        if (ns2 < steps) {
            next.w = q.plane[wbase + ulong(ns2) * 64ul];
            if ((ns2 & 1u) == 0u) {
                const uint mt = q.meta[mbase + ulong(ns2 >> 1u) * 64ul];
                next.s = ushort(mt & 0xFFFFu);
                next.b = ushort(mt >> 16u);
            }
        }
        auto a0 = at.slice<32, int(R)>(int(t * 32u), 0);
        auto bt = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage + buf * (32u * 32u), dextents<int, 2>{32, 32},
                         array<int, 2>{1, 32});
        auto b0 = bt.slice<32, 32>(0, 0);
        op.run(a0, b0, acc);
        if (t + 1u < steps) {
            dequant_q4_pairs(ahead, mystage + (buf ^ 1u) * (32u * 32u) + lane * 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        ahead = next;
    }
    threadgroup float *up_buf = gate_buf + 1024u;
    threadgroup float *mine = sg ? up_buf : gate_buf;
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint rowi = uint(ids[1]);
        if (rowi < live) {
            mine[rowi * 32u + uint(ids[0])] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32u + lane;
    const uint total = live * 32u;
    for (uint ati = tid; ati < total; ati += 64u) {
        const uint rowi = ati >> 5u;
        const uint col = ati & 31u;
        const uint prow = start + rowi;
        const float g = gate_buf[rowi * 32u + col];
        const float up = up_buf[rowi * 32u + col];
        const float rawv = (g / (1.0f + exp(-g))) * up;
        const float value = use_pw ? rawv * pw[prow] : rawv;
        act[ulong(prow) * outcols + n0 + col] = half(value);
    }
}

template <uint R, typename OutT>
__attribute__((noinline)) void moe_tiled_down_run(device const uint4 *plane, device const uint *meta,
                               device half *x, device OutT *out,
                               uint input_cols, uint outcols, uint row_base,
                               uint live, uint start, uint n0, uint lane,
                               threadgroup half *mystage) {
    const uint steps = input_cols >> 5u;
    const uint units = input_cols >> 6u;
    const uint row = row_base + n0 + lane;
    Q4Tiled q;
    q.plane = plane;
    q.meta = meta;
    q.groups = steps;
    q.units = units;
    q.tile = row >> 6u;
    q.row_in = row & 63u;
    const ulong wbase = ulong(q.tile) * steps * 64ul + q.row_in;
    const ulong mbase = ulong(q.tile) * units * 64ul + q.row_in;
    Q4Raw cur;
    cur.w = q.plane[wbase];
    const uint mt0 = q.meta[mbase];
    cur.s = ushort(mt0 & 0xFFFFu);
    cur.b = ushort(mt0 >> 16u);
    Q4Raw ahead = cur;
    if (1u < steps) {
        ahead.w = q.plane[wbase + 64ul];
    }
    dequant_q4_pairs(cur, mystage + lane * 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(R, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto at = tensor(x + ulong(start) * input_cols,
                     dextents<int, 2>{int(input_cols), int(R)},
                     array<int, 2>{1, int(input_cols)});
    auto a_first = at.slice<32, int(R)>(0, 0);
    auto bt_first = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage, dextents<int, 2>{32, 32},
                           array<int, 2>{1, 32}).slice<32, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    for (uint t = 0u; t < steps; ++t) {
        const uint buf = t & 1u;
        Q4Raw next = ahead;
        const uint ns2 = t + 2u;
        if (ns2 < steps) {
            next.w = q.plane[wbase + ulong(ns2) * 64ul];
            if ((ns2 & 1u) == 0u) {
                const uint mt = q.meta[mbase + ulong(ns2 >> 1u) * 64ul];
                next.s = ushort(mt & 0xFFFFu);
                next.b = ushort(mt >> 16u);
            }
        }
        auto a0 = at.slice<32, int(R)>(int(t * 32u), 0);
        auto bt = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage + buf * (32u * 32u), dextents<int, 2>{32, 32},
                         array<int, 2>{1, 32});
        auto b0 = bt.slice<32, 32>(0, 0);
        op.run(a0, b0, acc);
        if (t + 1u < steps) {
            dequant_q4_pairs(ahead, mystage + (buf ^ 1u) * (32u * 32u) + lane * 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        ahead = next;
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint rowi = uint(ids[1]);
        if (rowi < live) {
            out[ulong(start + rowi) * outcols + n0 + uint(ids[0])] = OutT(acc[i]);
        }
    }
}

// Column tile for short expert tiles: each lane holds one output column over
// the full input, for the tile's live rows.
template <uint R>
inline void moe_tiled_column_sums(device const uint4 *plane, device const uint *meta,
                                  device const half *x, uint input_cols,
                                  uint tile, uint row_in, uint start,
                                  thread float (&sums)[R]) {
    const uint steps = input_cols >> 5u;
    const uint units = input_cols >> 6u;
    const ulong wbase = ulong(tile) * steps * 64ul + row_in;
    const ulong mbase = ulong(tile) * units * 64ul + row_in;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) sums[r] = 0.0f;
    device const uint4 *xrow[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r)
        xrow[r] = reinterpret_cast<device const uint4 *>(x + ulong(start + r) * input_cols);
    uint4 wv = plane[wbase];
    uint mt = meta[mbase];
    for (uint g = 0u; g < steps; ++g) {
        uint4 nextw = wv;
        uint nextm = mt;
        if (g + 1u < steps) {
            nextw = plane[wbase + ulong(g + 1u) * 64ul];
            if (((g + 1u) & 1u) == 0u) nextm = meta[mbase + ulong((g + 1u) >> 1u) * 64ul];
        }
        const float sc = bf16_value(ushort(mt & 0xFFFFu));
        const float bi = bf16_value(ushort(mt >> 16u));
        const float2 sc2 = float2(sc);
        const float2 adj2 = float2(bi - 1024.0f * sc);
        const uint ws[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint word = ws[wi];
            const float2 c0 = float2(as_type<half2>((word & 0x000F000Fu) | 0x64006400u));
            const float2 c1 = float2(as_type<half2>(((word >> 4u) & 0x000F000Fu) | 0x64006400u));
            const float2 c2 = float2(as_type<half2>(((word >> 8u) & 0x000F000Fu) | 0x64006400u));
            const float2 c3 = float2(as_type<half2>(((word >> 12u) & 0x000F000Fu) | 0x64006400u));
            const float2 f0 = fma(c0, sc2, adj2);
            const float2 f1 = fma(c1, sc2, adj2);
            const float2 f2 = fma(c2, sc2, adj2);
            const float2 f3 = fma(c3, sc2, adj2);
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const uint4 q = xrow[r][g * 4u + wi];
                const float2 x0 = float2(as_type<half2>(q.x));
                const float2 x1 = float2(as_type<half2>(q.y));
                const float2 x2 = float2(as_type<half2>(q.z));
                const float2 x3 = float2(as_type<half2>(q.w));
                sums[r] += f0.x * x0.x + f0.y * x0.y + f1.x * x1.x + f1.y * x1.y
                         + f2.x * x2.x + f2.y * x2.y + f3.x * x3.x + f3.y * x3.y;
            }
        }
        wv = nextw;
        mt = nextm;
    }
}

template <uint R>
inline void moe_tiled_gate_up_col(device const uint4 *gate_plane, device const uint *gate_meta,
                                  device const uint4 *up_plane, device const uint *up_meta,
                                  device half *x, device const float *pw, device half *act,
                                  uint input_cols, uint outcols, uint expert, uint live,
                                  uint start, uint n0, uint sg, uint lane,
                                  threadgroup float *gate_sh, bool use_pw) {
    const uint row = expert * outcols + n0 + lane;
    device const uint4 *plane = sg ? up_plane : gate_plane;
    device const uint *meta = sg ? up_meta : gate_meta;
    float sums[R];
    moe_tiled_column_sums<R>(plane, meta, x, input_cols, row >> 6u, row & 63u, start, sums);
    if (!sg) {
        #pragma unroll
        for (uint r = 0u; r < R; ++r) gate_sh[r * 32u + lane] = sums[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) {
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            const float gv = gate_sh[r * 32u + lane];
            const float val = (gv / (1.0f + exp(-gv))) * sums[r];
            const uint prow = start + r;
            act[ulong(prow) * outcols + n0 + lane] = half(use_pw ? val * pw[prow] : val);
        }
    }
}

template <uint R>
inline void moe_tiled_down_col(device const uint4 *plane, device const uint *meta,
                               device half *x, device float *out, uint input_cols,
                               uint outcols, uint expert, uint live, uint start,
                               uint n0, uint lane) {
    const uint col = n0 + lane;
    const uint row = expert * outcols + col;
    float sums[R];
    moe_tiled_column_sums<R>(plane, meta, x, input_cols, row >> 6u, row & 63u, start, sums);
    #pragma unroll
    for (uint r = 0u; r < R; ++r)
        out[ulong(start + r) * outcols + col] = sums[r];
}

template <uint R>
inline void moe_tiled_gate_up_run_sb(device const uint4 *plane_sel, device const uint *meta_sel,
                                     device half *x, device const float *pw, device half *act,
                                     uint input_cols, uint outcols, uint row_base,
                                     uint live, uint start, uint n0, uint sg, uint lane,
                                     bool use_pw, threadgroup half *mystage,
                                     threadgroup float *gate_buf) {
    const uint steps = input_cols >> 5u;
    const uint units = input_cols >> 6u;
    const uint row = row_base + n0 + lane;
    Q4Tiled q;
    q.plane = plane_sel;
    q.meta = meta_sel;
    q.groups = steps;
    q.units = units;
    q.tile = row >> 6u;
    q.row_in = row & 63u;
    const ulong wbase = ulong(q.tile) * steps * 64ul + q.row_in;
    const ulong mbase = ulong(q.tile) * units * 64ul + q.row_in;
    Q4Raw cur;
    cur.w = q.plane[wbase];
    const uint mt0 = q.meta[mbase];
    cur.s = ushort(mt0 & 0xFFFFu);
    cur.b = ushort(mt0 >> 16u);
    Q4Raw ahead = cur;
    if (1u < steps) {
        ahead.w = q.plane[wbase + 64ul];
    }
    dequant_q4_pairs(cur, mystage + lane * 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(R, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto at = tensor(x + ulong(start) * input_cols,
                     dextents<int, 2>{int(input_cols), int(R)},
                     array<int, 2>{1, int(input_cols)});
    auto a_first = at.slice<32, int(R)>(0, 0);
    auto bt_first = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage, dextents<int, 2>{32, 32},
                           array<int, 2>{1, 32}).slice<32, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    for (uint t = 0u; t < steps; ++t) {
        Q4Raw next = ahead;
        const uint ns2 = t + 2u;
        if (ns2 < steps) {
            next.w = q.plane[wbase + ulong(ns2) * 64ul];
            if ((ns2 & 1u) == 0u) {
                const uint mt = q.meta[mbase + ulong(ns2 >> 1u) * 64ul];
                next.s = ushort(mt & 0xFFFFu);
                next.b = ushort(mt >> 16u);
            }
        }
        auto a0 = at.slice<32, int(R)>(int(t * 32u), 0);
        auto bt = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage, dextents<int, 2>{32, 32},
                         array<int, 2>{1, 32});
        auto b0 = bt.slice<32, 32>(0, 0);
        op.run(a0, b0, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1u < steps) {
            dequant_q4_pairs(ahead, mystage + lane * 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ahead = next;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *up_buf = gate_buf + R * 32u;
    threadgroup float *mine = sg ? up_buf : gate_buf;
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint rowi = uint(ids[1]);
        if (rowi < live) {
            mine[rowi * 32u + uint(ids[0])] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32u + lane;
    const uint total = live * 32u;
    for (uint ati = tid; ati < total; ati += 64u) {
        const uint rowi = ati >> 5u;
        const uint col = ati & 31u;
        const uint prow = start + rowi;
        const float g = gate_buf[rowi * 32u + col];
        const float up = up_buf[rowi * 32u + col];
        const float rawv = (g / (1.0f + exp(-g))) * up;
        const float value = use_pw ? rawv * pw[prow] : rawv;
        act[ulong(prow) * outcols + n0 + col] = half(value);
    }
}

template <uint R>
inline void moe_tiled_down_run_sb(device const uint4 *plane, device const uint *meta,
                                  device half *x, device float *out,
                                  uint input_cols, uint outcols, uint row_base,
                                  uint live, uint start, uint n0, uint lane,
                                  threadgroup half *mystage) {
    const uint steps = input_cols >> 5u;
    const uint units = input_cols >> 6u;
    const uint row = row_base + n0 + lane;
    Q4Tiled q;
    q.plane = plane;
    q.meta = meta;
    q.groups = steps;
    q.units = units;
    q.tile = row >> 6u;
    q.row_in = row & 63u;
    const ulong wbase = ulong(q.tile) * steps * 64ul + q.row_in;
    const ulong mbase = ulong(q.tile) * units * 64ul + q.row_in;
    Q4Raw cur;
    cur.w = q.plane[wbase];
    const uint mt0 = q.meta[mbase];
    cur.s = ushort(mt0 & 0xFFFFu);
    cur.b = ushort(mt0 >> 16u);
    Q4Raw ahead = cur;
    if (1u < steps) {
        ahead.w = q.plane[wbase + 64ul];
    }
    dequant_q4_pairs(cur, mystage + lane * 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(R, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto at = tensor(x + ulong(start) * input_cols,
                     dextents<int, 2>{int(input_cols), int(R)},
                     array<int, 2>{1, int(input_cols)});
    auto a_first = at.slice<32, int(R)>(0, 0);
    auto bt_first = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage, dextents<int, 2>{32, 32},
                           array<int, 2>{1, 32}).slice<32, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(bt_first), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    for (uint t = 0u; t < steps; ++t) {
        Q4Raw next = ahead;
        const uint ns2 = t + 2u;
        if (ns2 < steps) {
            next.w = q.plane[wbase + ulong(ns2) * 64ul];
            if ((ns2 & 1u) == 0u) {
                const uint mt = q.meta[mbase + ulong(ns2 >> 1u) * 64ul];
                next.s = ushort(mt & 0xFFFFu);
                next.b = ushort(mt >> 16u);
            }
        }
        auto a0 = at.slice<32, int(R)>(int(t * 32u), 0);
        auto bt = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(mystage, dextents<int, 2>{32, 32},
                         array<int, 2>{1, 32});
        auto b0 = bt.slice<32, 32>(0, 0);
        op.run(a0, b0, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1u < steps) {
            dequant_q4_pairs(ahead, mystage + lane * 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ahead = next;
    }
    #pragma unroll
    for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ids = acc.get_multidimensional_index(i);
        const uint rowi = uint(ids[1]);
        if (rowi < live) {
            out[ulong(start + rowi) * outcols + n0 + uint(ids[0])] = acc[i];
        }
    }
}

kernel void moe_q4_gate_up_tiled(device const uint4 *gate_plane [[buffer(0)]],
                                 device const uint *gate_meta [[buffer(1)]],
                                 device const uint4 *up_plane [[buffer(2)]],
                                 device const uint *up_meta [[buffer(3)]],
                                 device half *x [[buffer(4)]],
                                 device const uint *padded [[buffer(5)]],
                                 device const uint *tiles [[buffer(6)]],
                                 device const float *pw [[buffer(7)]],
                                 device half *act [[buffer(8)]],
                                 device const uint *counts [[buffer(9)]],
                                 constant uint *p [[buffer(10)]],
                                 device const uint4 *sg_plane [[buffer(11)]],
                                 device const uint *sg_meta [[buffer(12)]],
                                 device const uint4 *su_plane [[buffer(13)]],
                                 device const uint *su_meta [[buffer(14)]],
                                 device half *shared_x [[buffer(15)]],
                                 device half *shared_act [[buffer(16)]],
                                 device const uint *args [[buffer(17)]],
                                 uint flat [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup half stage[4096u];
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint n0 = col_tile * 32u;
    const uint input_cols = p[0];
    const uint outcols = p[1];
    threadgroup half *mystage = stage + sg * (2u * 32u * 32u);
    threadgroup float *gate_buf = reinterpret_cast<threadgroup float *>(stage);
    const uint total = args[11];
    const uint rows = p[5];
    const uint extra = (rows + pad - 1u) / pad;
    if (tile_idx >= total) {
        const uint sidx = tile_idx - total;
        if (sidx >= extra) return;
        const uint start = sidx * pad;
        const uint live = min(pad, rows - start);
        device const uint4 *plane = sg ? su_plane : sg_plane;
        device const uint *meta = sg ? su_meta : sg_meta;
        if (live <= 8u) {
            moe_tiled_gate_up_run<8>(plane, meta, shared_x, pw, shared_act, input_cols, outcols,
                0u, live, start, n0, sg, lane, false, mystage, gate_buf);
        } else if (live <= 16u) {
            moe_tiled_gate_up_run<16>(plane, meta, shared_x, pw, shared_act, input_cols, outcols,
                0u, live, start, n0, sg, lane, false, mystage, gate_buf);
        } else if (live <= 24u) {
            moe_tiled_gate_up_run<24>(plane, meta, shared_x, pw, shared_act, input_cols, outcols,
                0u, live, start, n0, sg, lane, false, mystage, gate_buf);
        } else {
            moe_tiled_gate_up_run<32>(plane, meta, shared_x, pw, shared_act, input_cols, outcols,
                0u, live, start, n0, sg, lane, false, mystage, gate_buf);
        }
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint row_base = expert * outcols;
    device const uint4 *plane = sg ? up_plane : gate_plane;
    device const uint *meta = sg ? up_meta : gate_meta;
    if (live <= 8u) {
        moe_tiled_gate_up_run<8>(plane, meta, x, pw, act, input_cols, outcols,
            row_base, live, start, n0, sg, lane, true, mystage, gate_buf);
    } else if (live <= 16u) {
        moe_tiled_gate_up_run<16>(plane, meta, x, pw, act, input_cols, outcols,
            row_base, live, start, n0, sg, lane, true, mystage, gate_buf);
    } else if (live <= 24u) {
        moe_tiled_gate_up_run<24>(plane, meta, x, pw, act, input_cols, outcols,
            row_base, live, start, n0, sg, lane, true, mystage, gate_buf);
    } else {
        moe_tiled_gate_up_run<32>(plane, meta, x, pw, act, input_cols, outcols,
            row_base, live, start, n0, sg, lane, true, mystage, gate_buf);
    }
}

kernel void moe_q4_down_tiled(device const uint4 *plane [[buffer(0)]],
                              device const uint *meta [[buffer(1)]],
                              device half *x [[buffer(2)]],
                              device const uint *padded [[buffer(3)]],
                              device const uint *tiles [[buffer(4)]],
                              device const uint *counts [[buffer(5)]],
                              device half *out [[buffer(6)]],
                              constant uint *p [[buffer(7)]],
                              device const uint4 *sd_plane [[buffer(8)]],
                              device const uint *sd_meta [[buffer(9)]],
                              device half *shared_in [[buffer(10)]],
                              device float *shared_out [[buffer(11)]],
                              device const uint *args [[buffer(12)]],
                              uint flat [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup half stage[4096u];
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint n0 = col_tile * 64u + sg * 32u;
    const uint input_cols = p[0];
    const uint outcols = p[1];
    threadgroup half *mystage = stage + sg * (2u * 32u * 32u);
    const uint total = args[11];
    const uint rows = p[5];
    const uint extra = (rows + pad - 1u) / pad;
    if (tile_idx >= total) {
        const uint sidx = tile_idx - total;
        if (sidx >= extra) return;
        const uint start = sidx * pad;
        const uint live = min(pad, rows - start);
        if (live <= 8u) {
            moe_tiled_down_run<8>(sd_plane, sd_meta, shared_in, shared_out, input_cols, outcols,
                0u, live, start, n0, lane, mystage);
        } else if (live <= 16u) {
            moe_tiled_down_run<16>(sd_plane, sd_meta, shared_in, shared_out, input_cols, outcols,
                0u, live, start, n0, lane, mystage);
        } else if (live <= 24u) {
            moe_tiled_down_run<24>(sd_plane, sd_meta, shared_in, shared_out, input_cols, outcols,
                0u, live, start, n0, lane, mystage);
        } else {
            moe_tiled_down_run<32>(sd_plane, sd_meta, shared_in, shared_out, input_cols, outcols,
                0u, live, start, n0, lane, mystage);
        }
        return;
    }
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint row_base = expert * outcols;
    if (live <= 8u) {
        moe_tiled_down_run<8>(plane, meta, x, out, input_cols, outcols,
            row_base, live, start, n0, lane, mystage);
    } else if (live <= 16u) {
        moe_tiled_down_run<16>(plane, meta, x, out, input_cols, outcols,
            row_base, live, start, n0, lane, mystage);
    } else if (live <= 24u) {
        moe_tiled_down_run<24>(plane, meta, x, out, input_cols, outcols,
            row_base, live, start, n0, lane, mystage);
    } else {
        moe_tiled_down_run<32>(plane, meta, x, out, input_cols, outcols,
            row_base, live, start, n0, lane, mystage);
    }
}

kernel void moe_q4_gate_up_mp_tiled_tree(device const uint4 *gate_plane [[buffer(0)]],
                                         device const uint *gate_meta [[buffer(1)]],
                                         device const uint4 *up_plane [[buffer(2)]],
                                         device const uint *up_meta [[buffer(3)]],
                                         device const uint4 *sg_plane [[buffer(4)]],
                                         device const uint *sg_meta [[buffer(5)]],
                                         device const uint4 *su_plane [[buffer(6)]],
                                         device const uint *su_meta [[buffer(7)]],
                                         device half *x [[buffer(8)]],
                                         device const uint *padded [[buffer(9)]],
                                         device const uint *tiles [[buffer(10)]],
                                         device const float *pw [[buffer(11)]],
                                         device half *act [[buffer(12)]],
                                         device const uint *counts [[buffer(13)]],
                                         device half *shared_x [[buffer(14)]],
                                         device half *shared_act [[buffer(15)]],
                                         device const uint *args [[buffer(16)]],
                                         constant uint *p [[buffer(17)]],
                                         threadgroup half *stage [[threadgroup(0)]],
                                         uint flat [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint rows = p[5];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint n0 = col_tile * 32u;
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint extra = p[6];
    threadgroup float *gate_sh = reinterpret_cast<threadgroup float *>(stage);
    if (tile_idx < extra) {
        const uint chunk = (rows + extra - 1u) / extra;
        const uint r0 = tile_idx * chunk;
        if (r0 >= rows) return;
        const uint slive = min(chunk, rows - r0);
        if (slive == 1u) {
            moe_tiled_gate_up_col<1>(sg_plane, sg_meta, su_plane, su_meta,
                shared_x, pw, shared_act, input_cols, outcols, 0u, 1u, r0, n0, sg, lane, gate_sh, false);
        } else if (slive == 2u) {
            moe_tiled_gate_up_col<2>(sg_plane, sg_meta, su_plane, su_meta,
                shared_x, pw, shared_act, input_cols, outcols, 0u, 2u, r0, n0, sg, lane, gate_sh, false);
        } else if (slive == 3u) {
            moe_tiled_gate_up_col<3>(sg_plane, sg_meta, su_plane, su_meta,
                shared_x, pw, shared_act, input_cols, outcols, 0u, 3u, r0, n0, sg, lane, gate_sh, false);
        } else if (slive == 4u) {
            moe_tiled_gate_up_col<4>(sg_plane, sg_meta, su_plane, su_meta,
                shared_x, pw, shared_act, input_cols, outcols, 0u, 4u, r0, n0, sg, lane, gate_sh, false);
        } else if (slive == 5u) {
            moe_tiled_gate_up_col<5>(sg_plane, sg_meta, su_plane, su_meta,
                shared_x, pw, shared_act, input_cols, outcols, 0u, 5u, r0, n0, sg, lane, gate_sh, false);
        } else if (slive == 6u) {
            moe_tiled_gate_up_col<6>(sg_plane, sg_meta, su_plane, su_meta,
                shared_x, pw, shared_act, input_cols, outcols, 0u, 6u, r0, n0, sg, lane, gate_sh, false);
        } else if (slive == 7u) {
            moe_tiled_gate_up_col<7>(sg_plane, sg_meta, su_plane, su_meta,
                shared_x, pw, shared_act, input_cols, outcols, 0u, 7u, r0, n0, sg, lane, gate_sh, false);
        } else {
            moe_tiled_gate_up_col<8>(sg_plane, sg_meta, su_plane, su_meta,
                shared_x, pw, shared_act, input_cols, outcols, 0u, 8u, r0, n0, sg, lane, gate_sh, false);
        }
        return;
    }
    const uint tile = tiles[tile_idx - extra];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    if (live == 1u) {
        moe_tiled_gate_up_col<1>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, input_cols, outcols, expert, 1u, start, n0, sg, lane, gate_sh, true);
    } else if (live == 2u) {
        moe_tiled_gate_up_col<2>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, input_cols, outcols, expert, 2u, start, n0, sg, lane, gate_sh, true);
    } else if (live == 3u) {
        moe_tiled_gate_up_col<3>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, input_cols, outcols, expert, 3u, start, n0, sg, lane, gate_sh, true);
    } else if (live == 4u) {
        moe_tiled_gate_up_col<4>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, input_cols, outcols, expert, 4u, start, n0, sg, lane, gate_sh, true);
    } else if (live == 5u) {
        moe_tiled_gate_up_col<5>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, input_cols, outcols, expert, 5u, start, n0, sg, lane, gate_sh, true);
    } else if (live == 6u) {
        moe_tiled_gate_up_col<6>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, input_cols, outcols, expert, 6u, start, n0, sg, lane, gate_sh, true);
    } else if (live == 7u) {
        moe_tiled_gate_up_col<7>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, input_cols, outcols, expert, 7u, start, n0, sg, lane, gate_sh, true);
    } else {
        moe_tiled_gate_up_col<8>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, input_cols, outcols, expert, 8u, start, n0, sg, lane, gate_sh, true);
    }
}

kernel void moe_q4_down_mp_tiled_tree(device const uint4 *plane [[buffer(0)]],
                                      device const uint *meta [[buffer(1)]],
                                      device const uint4 *sd_plane [[buffer(2)]],
                                      device const uint *sd_meta [[buffer(3)]],
                                      device half *x [[buffer(4)]],
                                      device const uint *padded [[buffer(5)]],
                                      device const uint *tiles [[buffer(6)]],
                                      device const uint *counts [[buffer(7)]],
                                      device float *out [[buffer(8)]],
                                      device half *shared_x [[buffer(9)]],
                                      device float *shared_out [[buffer(10)]],
                                      device const uint *args [[buffer(11)]],
                                      constant uint *p [[buffer(12)]],
                                      threadgroup half *stage [[threadgroup(0)]],
                                      uint flat [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint rows = p[5];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint n0 = col_tile * 64u + sg * 32u;
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint extra = p[6];
    if (tile_idx < extra) {
        const uint chunk = (rows + extra - 1u) / extra;
        const uint r0 = tile_idx * chunk;
        if (r0 >= rows) return;
        const uint slive = min(chunk, rows - r0);
        if (slive == 1u) {
            moe_tiled_down_col<1>(sd_plane, sd_meta, shared_x, shared_out, input_cols, outcols,
                0u, 1u, r0, n0, lane);
        } else if (slive == 2u) {
            moe_tiled_down_col<2>(sd_plane, sd_meta, shared_x, shared_out, input_cols, outcols,
                0u, 2u, r0, n0, lane);
        } else if (slive == 3u) {
            moe_tiled_down_col<3>(sd_plane, sd_meta, shared_x, shared_out, input_cols, outcols,
                0u, 3u, r0, n0, lane);
        } else if (slive == 4u) {
            moe_tiled_down_col<4>(sd_plane, sd_meta, shared_x, shared_out, input_cols, outcols,
                0u, 4u, r0, n0, lane);
        } else if (slive == 5u) {
            moe_tiled_down_col<5>(sd_plane, sd_meta, shared_x, shared_out, input_cols, outcols,
                0u, 5u, r0, n0, lane);
        } else if (slive == 6u) {
            moe_tiled_down_col<6>(sd_plane, sd_meta, shared_x, shared_out, input_cols, outcols,
                0u, 6u, r0, n0, lane);
        } else if (slive == 7u) {
            moe_tiled_down_col<7>(sd_plane, sd_meta, shared_x, shared_out, input_cols, outcols,
                0u, 7u, r0, n0, lane);
        } else {
            moe_tiled_down_col<8>(sd_plane, sd_meta, shared_x, shared_out, input_cols, outcols,
                0u, 8u, r0, n0, lane);
        }
        return;
    }
    const uint tile = tiles[tile_idx - extra];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    if (live == 1u) {
        moe_tiled_down_col<1>(plane, meta, x, out, input_cols, outcols,
            expert, 1u, start, n0, lane);
    } else if (live == 2u) {
        moe_tiled_down_col<2>(plane, meta, x, out, input_cols, outcols,
            expert, 2u, start, n0, lane);
    } else if (live == 3u) {
        moe_tiled_down_col<3>(plane, meta, x, out, input_cols, outcols,
            expert, 3u, start, n0, lane);
    } else if (live == 4u) {
        moe_tiled_down_col<4>(plane, meta, x, out, input_cols, outcols,
            expert, 4u, start, n0, lane);
    } else if (live == 5u) {
        moe_tiled_down_col<5>(plane, meta, x, out, input_cols, outcols,
            expert, 5u, start, n0, lane);
    } else if (live == 6u) {
        moe_tiled_down_col<6>(plane, meta, x, out, input_cols, outcols,
            expert, 6u, start, n0, lane);
    } else if (live == 7u) {
        moe_tiled_down_col<7>(plane, meta, x, out, input_cols, outcols,
            expert, 7u, start, n0, lane);
    } else {
        moe_tiled_down_col<8>(plane, meta, x, out, input_cols, outcols,
            expert, 8u, start, n0, lane);
    }
}

// Decodes one pair-word word's first or last four codes as f32 values.
inline float4 q4f_quad_pairs(uint w, uint high) {
    const uint shift = high != 0u ? 8u : 0u;
    const uint p0 = ((w >> shift) & 0x000F000Fu) | 0x64006400u;
    const uint p1 = ((w >> (shift + 4u)) & 0x000F000Fu) | 0x64006400u;
    const half2 c0 = as_type<half2>(p0) - half2(1024.0h);
    const half2 c1 = as_type<half2>(p1) - half2(1024.0h);
    return float4(float2(c0), float2(c1));
}

struct Q4TileRow {
    device const uint4 *plane;
    device const uint *meta;
    uint tile;
    uint row_in;
    uint groups;
    uint units;
};

inline uint4 q4_tile_w(const Q4TileRow &r, uint b) {
    return r.plane[(ulong(r.tile) * r.groups + b) * 64ul + r.row_in];
}

inline void q4_tile_meta(const Q4TileRow &r, uint b, thread float &sc, thread float &bi) {
    const uint mt = r.meta[(ulong(r.tile) * r.units + (b >> 1u)) * 64ul + r.row_in];
    sc = bf16_value(ushort(mt & 0xFFFFu));
    bi = bf16_value(ushort(mt >> 16u));
}

template <uint R>
inline void moe_tiled_gate_up_run_f2(device const uint4 *gate_plane, device const uint *gate_meta,
                                     device const uint4 *up_plane, device const uint *up_meta,
                                     device const float *x, device const float *pw,
                                     device float *act, device const float *xsums,
                                     constant uint *p, uint expert, uint live,
                                     uint start, uint n0, uint lane) {
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint groups = input_cols >> 5u;
    const uint units = input_cols >> 6u;
    const uint nblocks = groups;
    const uint wr0 = expert * outcols + n0;
    const uint wr1 = wr0 + 1u;
    Q4TileRow g0 = {gate_plane, gate_meta, wr0 >> 6u, wr0 & 63u, groups, units};
    Q4TileRow u0 = {up_plane, up_meta, wr0 >> 6u, wr0 & 63u, groups, units};
    Q4TileRow g1 = {gate_plane, gate_meta, wr1 >> 6u, wr1 & 63u, groups, units};
    Q4TileRow u1 = {up_plane, up_meta, wr1 >> 6u, wr1 & 63u, groups, units};
    float gsum0[R], usum0[R], gsum1[R], usum1[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        gsum0[r] = 0.0f; usum0[r] = 0.0f; gsum1[r] = 0.0f; usum1[r] = 0.0f;
    }
    for (uint b = lane; b < nblocks; b += 32u) {
        const uint4 gw0 = q4_tile_w(g0, b);
        const uint4 uw0 = q4_tile_w(u0, b);
        const uint4 gw1 = q4_tile_w(g1, b);
        const uint4 uw1 = q4_tile_w(u1, b);
        float gs0, gb0, us0, ub0, gs1, gb1, us1, ub1;
        q4_tile_meta(g0, b, gs0, gb0);
        q4_tile_meta(u0, b, us0, ub0);
        q4_tile_meta(g1, b, gs1, gb1);
        q4_tile_meta(u1, b, us1, ub1);
        const uint g0w[4] = {gw0.x, gw0.y, gw0.z, gw0.w};
        const uint u0w[4] = {uw0.x, uw0.y, uw0.z, uw0.w};
        const uint g1w[4] = {gw1.x, gw1.y, gw1.z, gw1.w};
        const uint u1w[4] = {uw1.x, uw1.y, uw1.z, uw1.w};
        float dg0[R], du0[R], dg1[R], du1[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            dg0[r] = 0.0f; du0[r] = 0.0f; dg1[r] = 0.0f; du1[r] = 0.0f;
        }
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const float4 gg00 = q4f_quad_pairs(g0w[wi], 0u);
            const float4 gg01 = q4f_quad_pairs(g0w[wi], 1u);
            const float4 uu00 = q4f_quad_pairs(u0w[wi], 0u);
            const float4 uu01 = q4f_quad_pairs(u0w[wi], 1u);
            const float4 gg10 = q4f_quad_pairs(g1w[wi], 0u);
            const float4 gg11 = q4f_quad_pairs(g1w[wi], 1u);
            const float4 uu10 = q4f_quad_pairs(u1w[wi], 0u);
            const float4 uu11 = q4f_quad_pairs(u1w[wi], 1u);
            const uint xoff = b * 32u + wi * 8u;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= live) break;
                device const float *xp = x + ulong(start + r) * input_cols + xoff;
                const float4 xa = *reinterpret_cast<device const float4 *>(xp);
                const float4 xb = *reinterpret_cast<device const float4 *>(xp + 4u);
                dg0[r] += gg00.x * xa.x + gg00.y * xa.y + gg00.z * xa.z + gg00.w * xa.w
                        + gg01.x * xb.x + gg01.y * xb.y + gg01.z * xb.z + gg01.w * xb.w;
                du0[r] += uu00.x * xa.x + uu00.y * xa.y + uu00.z * xa.z + uu00.w * xa.w
                        + uu01.x * xb.x + uu01.y * xb.y + uu01.z * xb.z + uu01.w * xb.w;
                dg1[r] += gg10.x * xa.x + gg10.y * xa.y + gg10.z * xa.z + gg10.w * xa.w
                        + gg11.x * xb.x + gg11.y * xb.y + gg11.z * xb.z + gg11.w * xb.w;
                du1[r] += uu10.x * xa.x + uu10.y * xa.y + uu10.z * xa.z + uu10.w * xa.w
                        + uu11.x * xb.x + uu11.y * xb.y + uu11.z * xb.z + uu11.w * xb.w;
            }
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r >= live) break;
            const float xs = xsums[ulong(start + r) * nblocks + b];
            gsum0[r] += dg0[r] * gs0 + gb0 * xs;
            usum0[r] += du0[r] * us0 + ub0 * xs;
            gsum1[r] += dg1[r] * gs1 + gb1 * xs;
            usum1[r] += du1[r] * us1 + ub1 * xs;
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        const float g0 = simd_sum(gsum0[r]);
        const float u0 = simd_sum(usum0[r]);
        const float g1 = simd_sum(gsum1[r]);
        const float u1 = simd_sum(usum1[r]);
        if (lane == 0u) {
            const uint prow = start + r;
            const ulong base = ulong(prow) * outcols + n0;
            act[base] = (g0 / (1.0f + exp(-g0))) * u0 * pw[prow];
            act[base + 1ul] = (g1 / (1.0f + exp(-g1))) * u1 * pw[prow];
        }
    }
}

template <uint R>
inline void moe_tiled_gate_up_run_f(device const uint4 *gate_plane, device const uint *gate_meta,
                                    device const uint4 *up_plane, device const uint *up_meta,
                                    device const float *x, device const float *pw,
                                    device float *act, device const float *xsums,
                                    constant uint *p, uint expert, uint live,
                                    uint start, uint n0, uint lane) {
    const uint input_cols = p[0];
    const uint outcols = p[1];
    const uint groups = input_cols >> 5u;
    const uint units = input_cols >> 6u;
    const uint nblocks = groups;
    const uint wr = expert * outcols + n0;
    Q4TileRow g = {gate_plane, gate_meta, wr >> 6u, wr & 63u, groups, units};
    Q4TileRow u = {up_plane, up_meta, wr >> 6u, wr & 63u, groups, units};
    float gsum[R], usum[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) { gsum[r] = 0.0f; usum[r] = 0.0f; }
    for (uint b = lane; b < nblocks; b += 32u) {
        const uint4 gw = q4_tile_w(g, b);
        const uint4 uw = q4_tile_w(u, b);
        float gs, gb, us, ub;
        q4_tile_meta(g, b, gs, gb);
        q4_tile_meta(u, b, us, ub);
        const uint gws[4] = {gw.x, gw.y, gw.z, gw.w};
        const uint uws[4] = {uw.x, uw.y, uw.z, uw.w};
        float dg[R], du[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) { dg[r] = 0.0f; du[r] = 0.0f; }
        #pragma unroll
        for (uint wi = 0u; wi < 4u; ++wi) {
            const float4 gg0 = q4f_quad_pairs(gws[wi], 0u);
            const float4 gg1 = q4f_quad_pairs(gws[wi], 1u);
            const float4 uu0 = q4f_quad_pairs(uws[wi], 0u);
            const float4 uu1 = q4f_quad_pairs(uws[wi], 1u);
            const uint xoff = b * 32u + wi * 8u;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                if (r >= live) break;
                device const float *xp = x + ulong(start + r) * input_cols + xoff;
                const float4 xa = *reinterpret_cast<device const float4 *>(xp);
                const float4 xb = *reinterpret_cast<device const float4 *>(xp + 4u);
                dg[r] += gg0.x * xa.x + gg0.y * xa.y + gg0.z * xa.z + gg0.w * xa.w
                       + gg1.x * xb.x + gg1.y * xb.y + gg1.z * xb.z + gg1.w * xb.w;
                du[r] += uu0.x * xa.x + uu0.y * xa.y + uu0.z * xa.z + uu0.w * xa.w
                       + uu1.x * xb.x + uu1.y * xb.y + uu1.z * xb.z + uu1.w * xb.w;
            }
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r >= live) break;
            const float xs = xsums[ulong(start + r) * nblocks + b];
            gsum[r] += dg[r] * gs + gb * xs;
            usum[r] += du[r] * us + ub * xs;
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= live) break;
        const float gv = simd_sum(gsum[r]);
        const float uv = simd_sum(usum[r]);
        if (lane == 0u) {
            const uint prow = start + r;
            act[ulong(prow) * outcols + n0] = (gv / (1.0f + exp(-gv))) * uv * pw[prow];
        }
    }
}

kernel void moe_q4_gate_up_col_f_tiled(device const uint4 *gate_plane [[buffer(0)]],
                                       device const uint *gate_meta [[buffer(1)]],
                                       device const uint4 *up_plane [[buffer(2)]],
                                       device const uint *up_meta [[buffer(3)]],
                                       device const float *x [[buffer(4)]],
                                       device const uint *padded [[buffer(5)]],
                                       device const uint *tiles [[buffer(6)]],
                                       device const float *pw [[buffer(7)]],
                                       device float *act [[buffer(8)]],
                                       device const uint *counts [[buffer(9)]],
                                       constant uint *p [[buffer(10)]],
                                       device const float *xsums [[buffer(11)]],
                                       uint flat [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint n0 = col_tile * 16u + warp * 2u;
    if (n0 >= p[1]) return;
    if (live == 1u) {
        moe_tiled_gate_up_run_f2<1>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, xsums, p, expert, live, start, n0, lane);
    } else if (live == 2u) {
        moe_tiled_gate_up_run_f2<2>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, xsums, p, expert, live, start, n0, lane);
    } else if (live <= 4u) {
        moe_tiled_gate_up_run_f2<4>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, xsums, p, expert, live, start, n0, lane);
    } else {
        moe_tiled_gate_up_run_f<8>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, xsums, p, expert, live, start, n0, lane);
        moe_tiled_gate_up_run_f<8>(gate_plane, gate_meta, up_plane, up_meta,
            x, pw, act, xsums, p, expert, live, start, n0 + 1u, lane);
    }
}

kernel void moe_q4_down_col4_f_tiled(device const uint4 *plane [[buffer(0)]],
                                     device const uint *meta [[buffer(1)]],
                                     device const float *x [[buffer(2)]],
                                     device const uint *padded [[buffer(3)]],
                                     device const uint *tiles [[buffer(4)]],
                                     device const uint *counts [[buffer(5)]],
                                     device float *out [[buffer(6)]],
                                     constant uint *p [[buffer(7)]],
                                     device const float *xsums [[buffer(8)]],
                                     threadgroup float4 *stage [[threadgroup(0)]],
                                     uint flat [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const uint experts = p[2];
    const uint pad = p[3];
    const uint xtiles = p[4];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint hside = lane >> 4u;
    const uint sub = lane & 15u;
    const uint tile_idx = flat / xtiles;
    const uint col_tile = flat - tile_idx * xtiles;
    const uint tile = tiles[tile_idx];
    const uint expert = tile & 255u;
    const uint row0 = tile >> 8u;
    const uint count = counts[expert];
    if (expert >= experts || row0 >= count) return;
    const uint live = min(pad, count - row0);
    const uint start = padded[expert] + row0;
    const uint copy_rows = min(live, 8u);
    const uint total = copy_rows * 128u;
    for (uint i = tid; i < total; i += 256u) {
        const uint row = i >> 7u;
        const uint rem = i & 127u;
        const uint block = rem >> 3u;
        const uint chunk = rem & 7u;
        const float4 v = *reinterpret_cast<const device float4 *>(
            x + ulong(start + row) * 512u + block * 32u + chunk * 4u);
        stage[(row * 8u + chunk) * 16u + block] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base_col = col_tile * 64u + warp * 8u;
    const uint input_cols = 512u;
    const uint outcols = 2048u;
    const uint groups = input_cols >> 5u;
    const uint units = input_cols >> 6u;
    uint4 wv[4];
    float sc[4];
    float bi[4];
    #pragma unroll
    for (uint pair = 0u; pair < 4u; ++pair) {
        const uint col = base_col + pair * 2u + hside;
        const uint wrow = expert * outcols + col;
        const uint rowtile = wrow >> 6u;
        const uint row_in = wrow & 63u;
        wv[pair] = plane[(ulong(rowtile) * groups + sub) * 64ul + row_in];
        const uint mt = meta[(ulong(rowtile) * units + (sub >> 1u)) * 64ul + row_in];
        sc[pair] = bf16_value(ushort(mt & 0xFFFFu));
        bi[pair] = bf16_value(ushort(mt >> 16u));
    }
    float sums[4][8];
    #pragma unroll
    for (uint pair = 0u; pair < 4u; ++pair) {
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) sums[pair][r] = 0.0f;
    }
    #pragma unroll
    for (uint wi = 0u; wi < 4u; ++wi) {
        float4 f0[4];
        float4 f1[4];
        #pragma unroll
        for (uint pair = 0u; pair < 4u; ++pair) {
            const uint w = wi == 0u ? wv[pair].x : wi == 1u ? wv[pair].y : wi == 2u ? wv[pair].z : wv[pair].w;
            f0[pair] = q4f_quad_pairs(w, 0u);
            f1[pair] = q4f_quad_pairs(w, 1u);
        }
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r >= live) break;
            const float4 xa = stage[(r * 8u + 2u * wi) * 16u + sub];
            const float4 xb = stage[(r * 8u + 2u * wi + 1u) * 16u + sub];
            #pragma unroll
            for (uint pair = 0u; pair < 4u; ++pair) {
                sums[pair][r] += f0[pair].x * xa.x + f0[pair].y * xa.y + f0[pair].z * xa.z + f0[pair].w * xa.w
                               + f1[pair].x * xb.x + f1[pair].y * xb.y + f1[pair].z * xb.z + f1[pair].w * xb.w;
            }
        }
    }
    #pragma unroll
    for (uint pair = 0u; pair < 4u; ++pair) {
        const uint col = base_col + pair * 2u + hside;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r >= live) break;
            float total = sums[pair][r];
            total = fma(total, sc[pair], bi[pair] * xsums[ulong(start + r) * 16u + sub]);
            total += simd_shuffle_xor(total, 1u);
            total += simd_shuffle_xor(total, 2u);
            total += simd_shuffle_xor(total, 4u);
            total += simd_shuffle_xor(total, 8u);
            if (sub == 0u) {
                out[ulong(start + r) * outcols + col] = total;
            }
        }
    }
}
