// Row-wise greedy argmax over f32 logits, split across threadgroups.
#include <metal_stdlib>
using namespace metal;

inline bool argmax_better(float av, uint ai, float bv, uint bi) {
    return av > bv || (av == bv && ai < bi);
}

kernel void argmax_partial(device const float *logits [[buffer(0)]],
                           device float *vals [[buffer(1)]],
                           device uint *idxs [[buffer(2)]],
                           constant uint *p [[buffer(3)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const uint vocab = p[0];
    const uint rows = p[1];
    const uint splits = p[2];
    const uint row = tg / splits;
    const uint part = tg - row * splits;
    if (row >= rows) return;
    const uint begin = part * vocab / splits;
    const uint end = (part + 1u) * vocab / splits;
    device const float *src = logits + ulong(row) * vocab;
    float best = -__FLT_MAX__;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = begin + tid; i < end; i += 256u) {
        const float v = src[i];
        if (argmax_better(v, i, best, best_i)) {
            best = v;
            best_i = i;
        }
    }
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = best;
    si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const float ov = sv[tid + stride];
            const uint oi = si[tid + stride];
            if (argmax_better(ov, oi, sv[tid], si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        vals[row * splits + part] = sv[0];
        idxs[row * splits + part] = si[0];
    }
}

kernel void argmax_merge(device const float *vals [[buffer(0)]],
                         device const uint *idxs [[buffer(1)]],
                         device uint *tokens [[buffer(2)]],
                         constant uint *p [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[1];
    const uint splits = p[2];
    if (row >= rows || tid != 0u) return;
    float best = vals[row * splits];
    uint best_i = idxs[row * splits];
    for (uint s = 1u; s < splits; ++s) {
        const float v = vals[row * splits + s];
        const uint i = idxs[row * splits + s];
        if (argmax_better(v, i, best, best_i)) {
            best = v;
            best_i = i;
        }
    }
    tokens[row] = best_i;
}
