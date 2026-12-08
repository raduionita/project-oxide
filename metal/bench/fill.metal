// Microbenchmark kernels. Not part of any model path.
#include <metal_stdlib>
using namespace metal;

kernel void fill_u32(device uint *dst [[buffer(0)]],
                     constant uint &value [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
    dst[gid] = value;
}

kernel void touch_u32(device uint *dst [[buffer(0)]],
                      uint gid [[thread_position_in_grid]]) {
    dst[gid] = dst[gid] + 1u;
}
