// SplitMix64 in Metal. The host sampler's `Rng64::derive(seed, counter)` is a
// pure function of two integers; this kernel evaluates the same function on the
// GPU, so a GPU sampling path can draw from the host's stream instead of
// carrying state across the command buffer.
//
// Every arithmetic step is 64-bit wrapping, which matches Rust's
// `wrapping_add` / `wrapping_mul` exactly. The uniform variant reproduces the
// host's 24-bit mantissa conversion bit for bit.
#include <metal_stdlib>
using namespace metal;

constant ulong kGolden = 0x9E3779B97F4A7C15ul;
constant ulong kMul1 = 0xBF58476D1CE4E5B9ul;
constant ulong kMul2 = 0x94D049BB133111EBul;
constant ulong kCounter = 0xD1B54A32D192ED03ul;

inline ulong splitmix(ulong state) {
    state += kGolden;
    ulong z = state;
    z = (z ^ (z >> 30)) * kMul1;
    z = (z ^ (z >> 27)) * kMul2;
    return z ^ (z >> 31);
}

kernel void rng_derive(device const ulong *seeds [[buffer(0)]],
                       device const ulong *counters [[buffer(1)]],
                       device ulong *out [[buffer(2)]],
                       constant uint &count [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= count) {
        return;
    }
    out[gid] = splitmix(seeds[gid] ^ (counters[gid] * kCounter));
}

kernel void rng_uniform(device const ulong *seeds [[buffer(0)]],
                        device const ulong *counters [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant uint &count [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= count) {
        return;
    }
    ulong bits = splitmix(seeds[gid] ^ (counters[gid] * kCounter));
    out[gid] = float((bits >> 40) & 0xFFFFFFul) / 16777216.0f;
}
