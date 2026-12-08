// Measures the fp16 matrix-unit issue rate with no memory traffic.
//
// Eight independent accumulators keep the pipeline busy across the latency of a
// single multiply-accumulate. Each threadgroup is one simdgroup set of four.
#include <metal_stdlib>
using namespace metal;

kernel void simd_peak(device float *out [[buffer(0)]],
                      constant uint &iters [[buffer(1)]],
                      uint2 local [[thread_position_in_threadgroup]]) {
    simdgroup_half8x8 a = make_filled_simdgroup_matrix<half, 8, 8>(0.01h);
    simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8, 8>(0.02h);
    simdgroup_float8x8 acc[8];
    for (uint j = 0; j < 8u; ++j) {
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    // One accumulator per independent chain, so issue never waits on its own result.
    for (uint i = 0; i < iters; ++i) {
        for (uint j = 0; j < 8u; ++j) {
            simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
        }
    }
    threadgroup float scratch[8u * 64u];
    for (uint j = 0; j < 8u; ++j) {
        simdgroup_store(acc[j], &scratch[j * 64u], 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local.x == 0u) {
        out[0] = scratch[0];
    }
}
