// SwiGLU activation, in place on a pair of projections.
//
// `out = silu(gate) * up`, computed in one pass so the two fp32 FFN vectors are
// read once and the product is written once as `half` for the down projection.
#include <metal_stdlib>
using namespace metal;

kernel void swiglu(device const float *gate [[buffer(0)]],
                   device const float *up [[buffer(1)]],
                   device half *out [[buffer(2)]],
                   constant uint &count [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
    if (gid >= count) {
        return;
    }
    const float g = gate[gid];
    const float silu = g / (1.0f + exp(-g));
    out[gid] = half(silu * up[gid]);
}
