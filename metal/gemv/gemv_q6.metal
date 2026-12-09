// Affine 6-bit quantized GEMV (M = 1).
//
// 6-bit is engine-specific: five codes per `uint32`, 30 bits used, the top two
// bits of every word are zero. Five does not divide a power of two, so unlike
// the 2/4/8-bit layouts a row does not end on a word boundary and a `uint4`
// block can straddle both a word and a group. This kernel therefore walks each
// lane's contiguous 32-value chunk and indexes words directly instead of using
// vector loads; it is correct for any `group` that is a multiple of 5 and any
// `cols`, at the cost of throughput. The measured matrix reports that gap, and a
// word-aligned repack is a later optimisation rather than a correctness need.
#include <metal_stdlib>
using namespace metal;

constant uint kRowsPerThreadgroup = 4;

kernel void gemv_q6(device const uint *packed [[buffer(0)]],
                    device const half *scales [[buffer(1)]],
                    device const half *biases [[buffer(2)]],
                    device const half *x [[buffer(3)]],
                    device float *y [[buffer(4)]],
                    constant uint &cols [[buffer(5)]],
                    constant uint &group [[buffer(6)]],
                    constant uint &rows [[buffer(7)]],
                    uint tgid [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid * kRowsPerThreadgroup + sgid;
    if (row >= rows) {
        return;
    }

    // Codes are packed over the whole tensor, not per row: five codes do not
    // divide `cols`, so row `r` can start and end mid-word. Index the flat
    // stream instead of assuming a row-aligned start.
    const uint row_start = row * cols;
    device const half *srow = scales + row * (cols / group);
    device const half *brow = biases + row * (cols / group);

    float acc = 0.0f;
    for (uint base = lane * 32; base < cols; base += 1024) {
        const uint end = min(base + 32, cols);
        for (uint j = base; j < end; ++j) {
            const uint flat = row_start + j;
            const uint index = flat / 5;
            const uint slot = flat - index * 5;
            const float q = float((packed[index] >> (6 * slot)) & 0x3Fu);
            const uint g = j / group;
            acc += (q * float(srow[g]) + float(brow[g])) * float(x[j]);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}
