#include <metal_stdlib>
using namespace metal;

// Down projection for one adapter segment: t = A x.
kernel void lora_down(device const float *x [[buffer(0)]],
                      device const float *a [[buffer(1)]],
                      device float *t [[buffer(2)]],
                      constant uint *p [[buffer(3)]],
                      uint2 tgid [[threadgroup_position_in_grid]],
                      uint2 tid2 [[thread_position_in_threadgroup]]) {
    const uint tid = tid2.x;
    const uint cols = p[0];
    const uint rows = p[1];
    const uint x_ld = p[2];
    const uint t_stride = p[3];
    const uint rank_out = tgid.x;
    const uint row0 = tgid.y * 8u;
    const device float *arow = a + ulong(rank_out) * cols;

    // One thread group owns one rank row and eight input rows.
    float acc[8];
#pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        acc[i] = 0.0f;
    }
    for (uint c = tid; c < cols; c += 128u) {
        const float av = arow[c];
#pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const uint row = row0 + i;
            if (row < rows) {
                acc[i] += av * x[ulong(row) * x_ld + c];
            }
        }
    }

    threadgroup float partial[4][8];
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
#pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        const float v = simd_sum(acc[i]);
        if (lane == 0u) {
            partial[warp][i] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
        const uint row = row0 + tid;
        if (row < rows) {
            t[ulong(row) * t_stride + rank_out] =
                partial[0][tid] + partial[1][tid] + partial[2][tid] + partial[3][tid];
        }
    }
}

// Adds the low-rank update to the fused q/k/v projections.
kernel void lora_up_qkv_add(device const float *t [[buffer(0)]],
                            device const float *b [[buffer(1)]],
                            device float *yq [[buffer(2)]],
                            device float *yk [[buffer(3)]],
                            device float *yv [[buffer(4)]],
                            constant uint *p [[buffer(5)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint2 tid2 [[thread_position_in_threadgroup]]) {
    const uint tid = tid2.x;
    const uint rows = p[0];
    const uint t_stride = p[1];
    const float scale = as_type<float>(p[2]);
    const uint yq_ld = p[3];
    const uint ykv_ld = p[4];
    const uint q_out = p[5];
    const uint kv_out = p[6];
    const uint total = q_out + 2u * kv_out;
    const uint out0 = tgid.x * 64u;
    const uint row0 = tgid.y * 16u;
    if (out0 >= total) {
        return;
    }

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
    threadgroup float tsh[16 * 32];
    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint o = i >> 5u;
        const uint k = i & 31u;
        const uint go = out0 + o;
        bsh[i] = go < total ? b[ulong(go) * 32u + k] : 0.0f;
    }
    for (uint i = tid; i < 16u * 32u; i += 256u) {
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
    // With eight rows, all four groups take two rows so every thread works.
    const uint span = rows <= 8u ? 2u : 4u;
    const uint rr0 = rows <= 8u ? grp * 2u : grp * 4u;
#pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        if (j >= span) break;
        const uint rr = rr0 + j;
        const uint row = row0 + rr;
        if (row >= rows) {
            continue;
        }
        float sum = 0.0f;
#pragma unroll
        for (uint k = 0; k < 32u; ++k) {
            sum += bsh[ol * 32u + k] * tsh[rr * 32u + k];
        }
        y[ulong(row) * y_ld + local0 + ol] += scale * sum;
    }
}

// Adds the low-rank update to the attention output projection.
kernel void lora_up_o_add(device const float *t [[buffer(0)]],
                          device const float *b [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant uint *p [[buffer(3)]],
                          uint2 tgid [[threadgroup_position_in_grid]],
                          uint2 tid2 [[thread_position_in_threadgroup]]) {
    const uint tid = tid2.x;
    const uint rows = p[0];
    const uint t_stride = p[1];
    const float scale = as_type<float>(p[2]);
    const uint y_ld = p[3];
    const uint out_rows = p[4];
    const uint out0 = tgid.x * 64u;
    const uint row0 = tgid.y * 16u;
    if (out0 >= out_rows) {
        return;
    }

    threadgroup float bsh[64 * 32];
    threadgroup float tsh[16 * 32];
    for (uint i = tid; i < 64u * 32u; i += 256u) {
        const uint o = i >> 5u;
        const uint k = i & 31u;
        const uint go = out0 + o;
        bsh[i] = go < out_rows ? b[ulong(go) * 32u + k] : 0.0f;
    }
    for (uint i = tid; i < 16u * 32u; i += 256u) {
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
    const uint span = rows <= 8u ? 2u : 4u;
    const uint rr0 = rows <= 8u ? grp * 2u : grp * 4u;
#pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        if (j >= span) break;
        const uint rr = rr0 + j;
        const uint row = row0 + rr;
        if (row >= rows) {
            continue;
        }
        float sum = 0.0f;
#pragma unroll
        for (uint k = 0; k < 32u; ++k) {
            sum += bsh[ol * 32u + k] * tsh[rr * 32u + k];
        }
        y[ulong(row) * y_ld + go] += scale * sum;
    }
}

// Folds the low-rank update into the in-memory F16 weight copy.
kernel void lora_merge_w16(device const float *a [[buffer(0)]],
                           device const float *b [[buffer(1)]],
                           device half *w [[buffer(2)]],
                           constant uint &rows [[buffer(3)]],
                           constant uint &cols [[buffer(4)]],
                           constant uint &scale_bits [[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
    const uint total = rows * cols;
    if (gid >= total) {
        return;
    }
    const uint row = gid / cols;
    const uint col = gid - row * cols;
    float sum = 0.0f;
#pragma unroll
    for (uint r = 0; r < 32u; ++r) {
        sum += b[ulong(row) * 32u + r] * a[ulong(r) * cols + col];
    }
    const float scale = as_type<float>(scale_bits);
    w[gid] = half(float(w[gid]) + scale * sum);
}
