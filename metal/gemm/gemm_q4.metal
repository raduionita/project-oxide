// Affine 4-bit GEMM for prefill (M >= 32).
//
// The GEMV kernel reads every weight once per token; at M >= 32 that is no
// longer the right shape, because the same weight is needed by 32 or more rows
// of activations. This kernel tiles the output 32 (M) x 32 (N), stages one
// 32-value K slice of weights and activations in threadgroup memory, and lets
// every thread reuse the tile from there.
//
// The staging is **double buffered**: while a threadgroup computes the dot
// product for tile `t`, the loads for tile `t + 1` have already been issued into
// the other buffer. Metal issues loads asynchronously, so putting them before
// the arithmetic is what hides the latency; the single barrier at the end of the
// iteration both publishes the next tile and retires the one just consumed.
//
// Threadgroup memory is 2 buffers x 2 tiles x 32 x 32 floats = 16 KiB, exactly
// the static limit. Dequantization happens once per tile element (not once per
// output), which is the entire point of the tiling.
#include <metal_stdlib>
using namespace metal;

constant uint kTile = 32;

kernel void gemm_q4(device const uint *packed [[buffer(0)]],
                    device const half *scales [[buffer(1)]],
                    device const half *biases [[buffer(2)]],
                    device const float *x [[buffer(3)]],
                    device float *y [[buffer(4)]],
                    constant uint &cols [[buffer(5)]],
                    constant uint &group [[buffer(6)]],
                    constant uint &rows [[buffer(7)]],
                    constant uint &batch [[buffer(8)]],
                    uint2 tgid [[threadgroup_position_in_grid]],
                    uint2 tp [[thread_position_in_threadgroup]]) {
    const uint n0 = tgid.x * kTile;
    const uint m0 = tgid.y * kTile;

    // One thread per tile element: row `tp.x / 32`, column `tp.x % 32`.
    const uint tid = tp.x;
    const uint tile_row = tid / kTile;
    const uint tile_col = tid % kTile;
    const uint n = n0 + tile_col;
    const uint m = m0 + tile_row;

    const uint words = cols >> 3;
    const uint tiles = (cols + kTile - 1) / kTile;

    threadgroup float w_tile[2][kTile * kTile];
    threadgroup float x_tile[2][kTile * kTile];

    // Issues the loads for K tile `t` into buffer `buf`. No barrier here: the
    // point is that these loads are in flight while the previous tile computes.
    auto load = [&](uint t, uint buf) {
        const uint k0 = t * kTile;
        const uint k = k0 + tile_row;
        float w = 0.0f;
        if (n < rows && k < cols) {
            const uint word = packed[n * words + (k >> 3)];
            const float q = float((word >> (4 * (k & 7))) & 0xFu);
            const uint g = (n * cols + k) / group;
            w = q * float(scales[g]) + float(biases[g]);
        }
        w_tile[buf][tile_row * kTile + tile_col] = w;

        const uint kx = k0 + tile_col;
        float xv = 0.0f;
        if (m < batch && kx < cols) {
            xv = x[m * cols + kx];
        }
        x_tile[buf][tile_row * kTile + tile_col] = xv;
    };

    load(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint t = 0; t < tiles; ++t) {
        const uint cur = t & 1u;
        if (t + 1 < tiles) {
            // Issued before the arithmetic below so the memory system works
            // while this tile is reduced.
            load(t + 1, 1u - cur);
        }

        const uint k0 = t * kTile;
        const uint steps = min(kTile, cols - k0);
        for (uint kk = 0; kk < steps; ++kk) {
            acc += w_tile[cur][kk * kTile + tile_col] * x_tile[cur][tile_row * kTile + kk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n < rows && m < batch) {
        y[m * rows + n] = acc;
    }
}
