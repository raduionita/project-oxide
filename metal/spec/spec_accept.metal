// Device-side acceptance for the speculative decoder.
//
// The whole cycle is one dispatch: the rows of a verification pass land in
// `target_argmax`, the drafted tokens are beside them, and this kernel writes the
// accepted prefix and its length. The host reads `accepted_count` once, after the
// command buffer completes — so the cost of verifying a draft of depth D does not
// grow with D in host round trips, which is the only reason speculation can pay.
//
// Greedy and sampled modes share the kernel shape. The sampled variant adds the
// `min(1, p/q)` test with the host's uniform draws, mirrored exactly by
// `oxide_engine::spec::SpecAccept::accept_sampled`.
#include <metal_stdlib>
using namespace metal;

constant uint kMaxDepth = 8;

kernel void spec_accept(device const uint *draft [[buffer(0)]],
                        device const uint *target_argmax [[buffer(1)]],
                        constant uint &depth [[buffer(2)]],
                        device uint *accepted [[buffer(3)]],
                        device uint *accepted_count [[buffer(4)]],
                        uint tid [[thread_position_in_threadgroup]]) {
    if (tid != 0) {
        return;
    }
    uint count = 0;
    uint limit = min(depth, kMaxDepth);
    for (uint i = 0; i < limit; ++i) {
        if (draft[i] != target_argmax[i]) {
            break;
        }
        accepted[i] = draft[i];
        count += 1;
    }
    accepted_count[0] = count;
}

kernel void spec_accept_sampled(device const uint *draft [[buffer(0)]],
                                device const float *draft_prob [[buffer(1)]],
                                device const float *target_prob [[buffer(2)]],
                                device const float *draws [[buffer(3)]],
                                constant uint &depth [[buffer(4)]],
                                device uint *accepted [[buffer(5)]],
                                device uint *accepted_count [[buffer(6)]],
                                uint tid [[thread_position_in_threadgroup]]) {
    if (tid != 0) {
        return;
    }
    uint count = 0;
    uint limit = min(depth, kMaxDepth);
    for (uint i = 0; i < limit; ++i) {
        float q = draft_prob[i];
        float p = target_prob[i];
        // `draw * q < p` is `draw < min(1, p/q)` without a division, and it is
        // false for a zero draft probability, which can never be accepted.
        bool accepts = (q > 0.0f) && (draws[i] * q < p);
        if (!accepts) {
            break;
        }
        accepted[i] = draft[i];
        count += 1;
    }
    accepted_count[0] = count;
}
