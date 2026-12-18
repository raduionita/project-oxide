#include <metal_stdlib>
using namespace metal;

// Four-rank down projection sharing input rows across the rank group.
kernel void lora_down_x4(device const float *x [[buffer(0)]],
                         device const float *a [[buffer(1)]],
                         device float *t [[buffer(2)]],
                         constant uint *p [[buffer(3)]],
                         uint2 tgid [[threadgroup_position_in_grid]],
                         uint2 tid2 [[thread_position_in_threadgroup]]) {
    const uint cols = p[0];
    const uint rows = p[1];
    const uint x_ld = p[2];
    const uint t_stride = p[3];
    const uint tid = tid2.x;
    const uint rank0 = tgid.x * 4u;
    const uint row0 = tgid.y * 8u;

    float acc[4][8];
#pragma unroll
    for (uint r = 0; r < 4u; ++r) {
#pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            acc[r][i] = 0.0f;
        }
    }
    for (uint c = tid; c < cols; c += 128u) {
        float xv[8];
#pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const uint row = row0 + i;
            xv[i] = row < rows ? x[ulong(row) * x_ld + c] : 0.0f;
        }
#pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            const float av = a[ulong(rank0 + r) * cols + c];
#pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                if (row0 + i < rows) {
                    acc[r][i] += av * xv[i];
                }
            }
        }
    }

    threadgroup float partial[4][4][8];
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
#pragma unroll
    for (uint r = 0; r < 4u; ++r) {
#pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const float v = simd_sum(acc[r][i]);
            if (lane == 0u) {
                partial[r][warp][i] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
        const uint row = row0 + tid;
        if (row < rows) {
#pragma unroll
            for (uint r = 0; r < 4u; ++r) {
                t[ulong(row) * t_stride + rank0 + r] =
                    partial[r][0][tid] + partial[r][1][tid] + partial[r][2][tid] + partial[r][3][tid];
            }
        }
    }
}
