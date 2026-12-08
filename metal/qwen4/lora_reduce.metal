#pragma clang fp reassociate(off)
#include <metal_stdlib>
using namespace metal;

// Eight outputs per thread keep the scalar summation order bitwise exact.
kernel void lora_reduce_rows_v4(device const float *partial [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                constant uint *p [[buffer(0)]],
                                uint tid [[thread_position_in_grid]]) {
    const uint slices = p[0];
    const uint count = p[1];
    const uint stride = p[2];
    const uint base = tid * 8u;
    if (base >= count) {
        return;
    }
    if (base + 8u <= count) {
        float4 sum0 = float4(0.0f);
        float4 sum1 = float4(0.0f);
        for (uint s = 0u; s < slices; ++s) {
            const device float4 *src = reinterpret_cast<const device float4 *>(
                partial + ulong(s) * stride + base);
            sum0 += src[0];
            sum1 += src[1];
        }
        device float4 *dst = reinterpret_cast<device float4 *>(y + base);
        dst[0] = sum0;
        dst[1] = sum1;
        return;
    }
    for (uint i = base; i < count && i < base + 8u; ++i) {
        float sum = 0.0f;
        for (uint s = 0u; s < slices; ++s) {
            sum += partial[ulong(s) * stride + i];
        }
        y[i] = sum;
    }
}

template <uint S>
static inline void lora_reduce_rows_v4_unroll(device const float *partial,
                                               device float *y,
                                               constant uint *p,
                                               uint tid) {
    const uint count = p[1];
    const uint stride = p[2];
    const uint base = tid * 8u;
    if (base >= count) {
        return;
    }
    if (base + 8u <= count) {
        float4 sum0 = float4(0.0f);
        float4 sum1 = float4(0.0f);
#pragma unroll
        for (uint s = 0u; s < S; ++s) {
            const device float4 *src = reinterpret_cast<const device float4 *>(
                partial + ulong(s) * stride + base);
            sum0 += src[0];
            sum1 += src[1];
        }
        device float4 *dst = reinterpret_cast<device float4 *>(y + base);
        dst[0] = sum0;
        dst[1] = sum1;
        return;
    }
    for (uint i = base; i < count && i < base + 8u; ++i) {
        float sum = 0.0f;
#pragma unroll
        for (uint s = 0u; s < S; ++s) {
            sum += partial[ulong(s) * stride + i];
        }
        y[i] = sum;
    }
}

kernel void lora_reduce_rows_v4_s2(device const float *partial [[buffer(1)]],
                                   device float *y [[buffer(2)]],
                                   constant uint *p [[buffer(0)]],
                                   uint tid [[thread_position_in_grid]]) {
    lora_reduce_rows_v4_unroll<2>(partial, y, p, tid);
}

kernel void lora_reduce_rows_v4_s4(device const float *partial [[buffer(1)]],
                                   device float *y [[buffer(2)]],
                                   constant uint *p [[buffer(0)]],
                                   uint tid [[thread_position_in_grid]]) {
    lora_reduce_rows_v4_unroll<4>(partial, y, p, tid);
}
