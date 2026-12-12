// Affine 8-bit GEMM for blocks of rows (M up to 32).
//
// Same tiling as `gemm_q4`: a 32 (N) x 32 (M) output tile, one staged 32-value
// K slice of weights and activations in threadgroup memory, double buffered.
// The only difference is the unpack: one byte per value, four codes per word.
#include <metal_stdlib>
using namespace metal;

constant uint kTile = 32;

kernel void gemm_q8(device const uint *packed [[buffer(0)]],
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

    const uint words = cols >> 2;
    const uint tiles = (cols + kTile - 1) / kTile;

    threadgroup float w_tile[2][kTile * kTile];
    threadgroup float x_tile[2][kTile * kTile];

    // Issues the loads for K tile `t` into buffer `buf` without a barrier.
    auto load = [&](uint t, uint buf) {
        const uint k0 = t * kTile;
        const uint k = k0 + tile_row;
        float w = 0.0f;
        if (n < rows && k < cols) {
            const uint word = packed[n * words + (k >> 2)];
            const float q = float((word >> (8 * (k & 3))) & 0xFFu);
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
