#include <metal_stdlib>
using namespace metal;

// Large-row qkv update: one weight tile serves 64 rows.
kernel void lora_up_qkv_add_big(device const float *t [[buffer(0)]],
                                device const float *b [[buffer(1)]],
                                device float *yq [[buffer(2)]],
                                device float *yk [[buffer(3)]],
                                device float *yv [[buffer(4)]],
                                constant uint *p [[buffer(5)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint2 tid2 [[thread_position_in_threadgroup]]) {
    const uint rows = p[0];
    const uint t_stride = p[1];
    const float scale = as_type<float>(p[2]);
    const uint yq_ld = p[3];
    const uint ykv_ld = p[4];
    const uint q_out = p[5];
    const uint kv_out = p[6];
    const uint total = q_out + 2u * kv_out;
    const uint out0 = tgid.x * 64u;
    const uint row0 = tgid.y * 64u;
    if (out0 >= total) {
        return;
    }
    const uint tid = tid2.x;

    device float *y = yq;
    uint y_ld = yq_ld;
    uint local0 = out0;
    uint t_off = 0u;
    if (out0 >= q_out + kv_out) {
        y = yv;
        y_ld = ykv_ld;
        local0 = out0 - q_out - kv_out;
        t_off = 64u;
    } else if (out0 >= q_out) {
        y = yk;
        y_ld = ykv_ld;
        local0 = out0 - q_out;
        t_off = 32u;
    }

    threadgroup float bsh[64 * 32];
    threadgroup float tsh[64 * 32];
    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint o = i >> 5u;
        const uint k = i & 31u;
        const uint go = out0 + o;
        bsh[i] = go < total ? b[ulong(go) * 32u + k] : 0.0f;
    }
    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint r = i >> 5u;
        const uint k = i & 31u;
        const uint row = row0 + r;
        tsh[i] = row < rows ? t[ulong(row) * t_stride + t_off + k] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ol = tid & 63u;
    const uint grp = tid >> 6u;
    const uint go = out0 + ol;
    if (go >= total) {
        return;
    }
    float bv[32];
#pragma unroll
    for (uint k = 0; k < 32u; ++k) {
        bv[k] = bsh[ol * 32u + k];
    }
#pragma unroll
    for (uint j = 0; j < 16u; ++j) {
        const uint rr = grp * 16u + j;
        const uint row = row0 + rr;
        if (row >= rows) {
            continue;
        }
        float sum = 0.0f;
#pragma unroll
        for (uint k = 0; k < 32u; ++k) {
            sum += bv[k] * tsh[rr * 32u + k];
        }
        y[ulong(row) * y_ld + local0 + ol] += scale * sum;
    }
}

// Large-row output update: one weight tile serves 64 rows.
kernel void lora_up_o_add_big(device const float *t [[buffer(0)]],
                              device const float *b [[buffer(1)]],
                              device float *y [[buffer(2)]],
                              constant uint *p [[buffer(3)]],
                              uint2 tgid [[threadgroup_position_in_grid]],
                              uint2 tid2 [[thread_position_in_threadgroup]]) {
    const uint rows = p[0];
    const uint t_stride = p[1];
    const float scale = as_type<float>(p[2]);
    const uint y_ld = p[3];
    const uint out_rows = p[4];
    const uint out0 = tgid.x * 64u;
    const uint row0 = tgid.y * 64u;
    if (out0 >= out_rows) {
        return;
    }
    const uint tid = tid2.x;

    threadgroup float bsh[64 * 32];
    threadgroup float tsh[64 * 32];
    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint o = i >> 5u;
        const uint k = i & 31u;
        const uint go = out0 + o;
        bsh[i] = go < out_rows ? b[ulong(go) * 32u + k] : 0.0f;
    }
    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint r = i >> 5u;
        const uint k = i & 31u;
        const uint row = row0 + r;
        tsh[i] = row < rows ? t[ulong(row) * t_stride + k] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ol = tid & 63u;
    const uint grp = tid >> 6u;
    const uint go = out0 + ol;
    if (go >= out_rows) {
        return;
    }
    float bv[32];
#pragma unroll
    for (uint k = 0; k < 32u; ++k) {
        bv[k] = bsh[ol * 32u + k];
    }
#pragma unroll
    for (uint j = 0; j < 16u; ++j) {
        const uint rr = grp * 16u + j;
        const uint row = row0 + rr;
        if (row >= rows) {
            continue;
        }
        float sum = 0.0f;
#pragma unroll
        for (uint k = 0; k < 32u; ++k) {
            sum += bv[k] * tsh[rr * 32u + k];
        }
        y[ulong(row) * y_ld + go] += scale * sum;
    }
}
