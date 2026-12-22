// QSA indexer: pooled block keys, relu block scores, deterministic top-block
// selection and selected-KV flash attention.
//
// A block key is the float32 mean of its `ratio` raw indexer keys, normalized
// per head and rotated at the block's first position. A row's score is the sum
// over the indexer heads of relu(q . k) divided by sqrt(head_dim). Selection is
// a radix select on the non-negative float bits, with ties broken by the lower
// block id, which is the `qwen4_qsa::select_top` order.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// p = [rows, qk_width, k_offset, dim, ratio, pairs, theta bits, eps bits]
//
// Blocks are absolute, so a chunk that starts mid-block pools only what it can
// complete and carries the block's earlier tokens in the open ring.
kernel void qsa_pool_keys(device const float *qk [[buffer(0)]],
                          device const float *k_norm [[buffer(1)]],
                          device half *block_keys [[buffer(2)]],
                          constant uint *p [[buffer(3)]],
                          device const uint *positions [[buffer(4)]],
                          device float *open [[buffer(5)]],
                          uint block [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint qk_width = p[1];
    const uint k_offset = p[2];
    const uint dim = p[3];
    const uint ratio = p[4];
    const uint pairs = p[5];
    const float theta = as_type<float>(p[6]);
    const float eps = as_type<float>(p[7]);
    const uint first = positions[0];
    const uint b0 = first / ratio;
    const uint b_end = (first + rows) / ratio;
    threadgroup float sums[8];
    threadgroup float rotated[128];
    if (b0 + block < b_end) {
        const uint b = b0 + block;
        const uint begin = b * ratio;
        float value = 0.0f;
        for (uint t = 0u; t < ratio; ++t) {
            const uint pos = begin + t;
            const uint at = pos >= first
                ? (pos - first) * qk_width + k_offset + tid
                : (pos % ratio) * dim + tid;
            value += pos >= first ? qk[at] : open[at];
        }
        value /= float(ratio);
        const float part = simd_sum(value * value);
        if ((tid & 31u) == 0u) {
            sums[tid >> 5u] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint g = 0u; g < dim / 32u; ++g) {
            total += sums[g];
        }
        value = value * rsqrt(total / float(dim) + eps) * k_norm[tid];
        rotated[tid] = value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2u * pairs) {
            const uint pair = tid < pairs ? tid : tid - pairs;
            const float inv = powr(theta, float(2u * pair) / float(2u * pairs));
            const float angle = float(begin) / inv;
            const float sine = sin(angle);
            const float cosine = cos(angle);
            if (tid < pairs) {
                value = value * cosine - rotated[tid + pairs] * sine;
            } else {
                value = value * cosine + rotated[tid - pairs] * sine;
            }
        }
        block_keys[b * dim + tid] = half(value);
    }
    if (block == 0u) {
        for (uint i = 1u; i < ratio && i <= rows; ++i) {
            const uint row = rows - i;
            open[((first + row) % ratio) * dim + tid] =
                qk[row * qk_width + k_offset + tid];
        }
    }
}

// qsa_pool_keys for padded row-class plans: the live row count comes from a
// count buffer so padded rows never pool keys or touch the open ring.
kernel void qsa_pool_keys_masked(device const float *qk [[buffer(0)]],
                                 device const float *k_norm [[buffer(1)]],
                                 device half *block_keys [[buffer(2)]],
                                 constant uint *p [[buffer(3)]],
                                 device const uint *positions [[buffer(4)]],
                                 device float *open [[buffer(5)]],
                                 device const uint *count [[buffer(6)]],
                                 uint block [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = count[0];
    const uint qk_width = p[1];
    const uint k_offset = p[2];
    const uint dim = p[3];
    const uint ratio = p[4];
    const uint pairs = p[5];
    const float theta = as_type<float>(p[6]);
    const float eps = as_type<float>(p[7]);
    const uint first = positions[0];
    const uint b0 = first / ratio;
    const uint b_end = (first + rows) / ratio;
    threadgroup float sums[8];
    threadgroup float rotated[128];
    if (b0 + block < b_end) {
        const uint b = b0 + block;
        const uint begin = b * ratio;
        float value = 0.0f;
        for (uint t = 0u; t < ratio; ++t) {
            const uint pos = begin + t;
            const uint at = pos >= first
                ? (pos - first) * qk_width + k_offset + tid
                : (pos % ratio) * dim + tid;
            value += pos >= first ? qk[at] : open[at];
        }
        value /= float(ratio);
        const float part = simd_sum(value * value);
        if ((tid & 31u) == 0u) {
            sums[tid >> 5u] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint g = 0u; g < dim / 32u; ++g) {
            total += sums[g];
        }
        value = value * rsqrt(total / float(dim) + eps) * k_norm[tid];
        rotated[tid] = value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2u * pairs) {
            const uint pair = tid < pairs ? tid : tid - pairs;
            const float inv = powr(theta, float(2u * pair) / float(2u * pairs));
            const float angle = float(begin) / inv;
            const float sine = sin(angle);
            const float cosine = cos(angle);
            if (tid < pairs) {
                value = value * cosine - rotated[tid + pairs] * sine;
            } else {
                value = value * cosine + rotated[tid - pairs] * sine;
            }
        }
        block_keys[b * dim + tid] = half(value);
    }
    if (block == 0u) {
        for (uint i = 1u; i < ratio && i <= rows; ++i) {
            const uint row = rows - i;
            open[((first + row) % ratio) * dim + tid] =
                qk[row * qk_width + k_offset + tid];
        }
    }
}


// Query norm and partial RoPE, one threadgroup per row, heads*dim threads.
// p = [rows, heads, dim, qk_width, pairs, theta bits, eps bits]
kernel void qsa_prepare_queries(device float *qk [[buffer(0)]],
                                device const float *q_norm [[buffer(1)]],
                                device float *ready [[buffer(2)]],
                                device const uint *p [[buffer(3)]],
                                device const uint *positions [[buffer(4)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint heads = p[1];
    const uint dim = p[2];
    const uint qk_width = p[3];
    const uint pairs = p[4];
    const float theta = as_type<float>(p[5]);
    const float eps = as_type<float>(p[6]);
    const uint total_threads = heads * dim;
    if (row >= rows || tid >= total_threads) {
        return;
    }
    // One warp result per 32 values; a head owns four of them at dim 128.
    threadgroup float sums[16];
    threadgroup float rotated[512];
    const uint head = tid / dim;
    const uint at = tid - head * dim;
    const uint warps = dim / 32u;
    device float *q = qk + row * qk_width + head * dim;
    float value = q[at];
    const float part = simd_sum(value * value);
    if ((tid & 31u) == 0u) {
        sums[tid >> 5u] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0u; g < warps; ++g) {
        total += sums[head * warps + g];
    }
    value = value * rsqrt(total / float(dim) + eps) * q_norm[at];
    rotated[tid] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint position = positions[row];
    if (at < 2u * pairs) {
        const uint pair = at < pairs ? at : at - pairs;
        const float inv = powr(theta, float(2u * pair) / float(2u * pairs));
        const float angle = float(position) / inv;
        const float sine = sin(angle);
        const float cosine = cos(angle);
        if (at < pairs) {
            value = value * cosine - rotated[tid + pairs] * sine;
        } else {
            value = value * cosine + rotated[tid - pairs] * sine;
        }
    }
    ready[row * heads * dim + head * dim + at] = value;
}

// Block scores on the tensor pipe: 32 rows by 64 blocks, every indexer head.
// p = [row0, rows, max_blocks, batch_rows, heads, dim, ratio]
kernel void qsa_score_rows(device float *q [[buffer(0)]],
                           device half *keys [[buffer(1)]],
                           device float *scores [[buffer(2)]],
                           device const uint *p [[buffer(3)]],
                           device const uint *lengths [[buffer(4)]],
                           threadgroup float *scratch [[threadgroup(0)]],
                           uint3 tgid [[threadgroup_position_in_grid]],
                           uint tp [[thread_index_in_threadgroup]]) {
    const uint row0 = p[0];
    const uint rows = p[1];
    const uint max_blocks = p[2];
    const uint batch = p[3];
    const uint heads = p[4];
    const uint dim = p[5];
    const uint ratio = p[6];
    constexpr uint M = 32u;
    constexpr uint N = 64u;
    const uint n0 = tgid.x * N;
    const uint m0 = row0 + tgid.y * M;
    // The last row of the batch carries the longest prefix; positions only grow.
    const uint last = min(m0 - row0 + M, min(batch, rows - row0)) - 1u;
    const uint blocks = min(lengths[row0 + last] / ratio, max_blocks);
    if (m0 >= rows || n0 >= blocks) {
        return;
    }
    threadgroup float *head_tile = scratch;
    threadgroup float *sum_tile = scratch + M * N;
    for (uint i = tp; i < M * N; i += 128u) {
        sum_tile[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(M, N, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    for (uint head = 0u; head < heads; ++head) {
        auto qt = tensor(q + m0 * heads * dim + head * dim,
                         dextents<int, 2>{int(dim), int(M)}, array<int, 2>{1, int(heads * dim)});
        auto kt = tensor(keys + n0 * dim, dextents<int, 2>{int(dim), int(N)},
                         array<int, 2>{1, int(dim)});
        auto q0 = qt.slice<128, M>(0, 0);
        auto k0 = kt.slice<128, N>(0, 0);
        auto acc = op.get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        for (uint16_t i = 0u; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                acc[i] = 0.0f;
            }
        }
        op.run(q0, k0, acc);
        auto st = tensor(head_tile, dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
        auto s0 = st.slice<N, M>(0, 0);
        acc.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tp; i < M * N; i += 128u) {
            sum_tile[i] += max(head_tile[i], 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float divisor = sqrt(float(dim));
    for (uint i = tp; i < M * N; i += 128u) {
        const uint m = i / N;
        const uint n = i - m * N;
        if (m0 + m < rows && n0 + n < blocks) {
            scores[(tgid.y * M + m) * max_blocks + n0 + n] = sum_tile[i] / divisor;
        }
    }
}

// p = [batch_rows, max_blocks, top_blocks, words, ratio, row_base]
kernel void qsa_select_rows(device const float *scores [[buffer(0)]],
                            device const uint *lengths [[buffer(1)]],
                            device uint *bitmap [[buffer(2)]],
                            device const uint *p [[buffer(3)]],
                            threadgroup uint *hist [[threadgroup(0)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint batch = p[0];
    const uint max_blocks = p[1];
    const uint top = p[2];
    const uint words = p[3];
    const uint ratio = p[4];
    const uint base = p[5];
    if (row >= batch) {
        return;
    }
    const uint length = lengths[base + row];
    const uint count = min(length / ratio, max_blocks);
    const bool partial = length % ratio != 0u && count < max_blocks;
    // A short history selects every block; write the bitmap directly.
    if (top >= count) {
        const uint active = min(words, (count + uint(partial) + 31u) / 32u);
        for (uint w = tid; w < active; w += 256u) {
            const uint start = w * 32u;
            uint bits = 0u;
            if (start < count) {
                const uint n = min(32u, count - start);
                bits = n == 32u ? 0xFFFFFFFFu : ((1u << n) - 1u);
            }
            if (partial && (count >> 5u) == w) {
                bits |= 1u << (count & 31u);
            }
            bitmap[row * words + w] = bits;
        }
        return;
    }
    const uint active = min(words, (count + uint(partial) + 31u) / 32u);
    for (uint w = tid; w < active; w += 256u) {
        bitmap[row * words + w] = 0u;
    }
    if (top == 0u) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The incomplete current block is attended as the tail, not scored.
    if (tid == 0u && partial) {
        bitmap[row * words + count / 32u] |= 1u << (count & 31u);
    }
    // A short history selects every complete block; the sparse tile then equals dense.
    if (count == 0u) {
        return;
    }
    device const float *row_scores = scores + row * max_blocks;
    threadgroup uint cut[2];
    threadgroup uint ties[256];
    threadgroup uint bases[256];
    if (tid == 0u) {
        cut[0] = 0u;
        cut[1] = min(top, count);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Four 8-bit radix passes pin the cutoff key exactly.
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint mask = pass == 0u ? 0u : (0xFFFFFFFFu << (shift + 8u));
        const uint prefix = cut[0];
        const uint remaining = cut[1];
        for (uint b = tid; b < 256u; b += 256u) {
            hist[b] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Count only keys that still match the prefix chosen so far.
        for (uint at = tid; at < count; at += 256u) {
            const uint key = as_type<uint>(row_scores[at]);
            if ((key & mask) == prefix) {
                atomic_fetch_add_explicit(reinterpret_cast<threadgroup atomic_uint *>(&hist[(key >> shift) & 255u]),
                                          1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Scan the histogram bins in parallel from the top.
        const uint lane = tid & 31u;
        const uint warp = tid >> 5u;
        const uint v = hist[255u - tid];
        uint scan = v;
        #pragma unroll
        for (uint off = 1u; off < 32u; off <<= 1u) {
            const uint src = lane >= off ? lane - off : 0u;
            const uint other = simd_shuffle(scan, ushort(src));
            if (lane >= off) {
                scan += other;
            }
        }
        if (lane == 31u) {
            ties[warp] = scan;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            uint ws = lane < 8u ? ties[lane] : 0u;
            #pragma unroll
            for (uint off = 1u; off < 8u; off <<= 1u) {
                const uint src = lane >= off ? lane - off : 0u;
                const uint other = simd_shuffle(ws, ushort(src));
                if (lane >= off && lane < 8u) {
                    ws += other;
                }
            }
            if (lane < 8u) {
                ties[lane] = ws;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pref = scan + (warp > 0u ? ties[warp - 1u] : 0u);
        const uint prev = pref - v;
        if (pref >= remaining && prev < remaining) {
            cut[0] = prefix | ((255u - tid) << shift);
            cut[1] = remaining - prev;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // `cut[0]` is the exact cutoff key; `cut[1]` equals at it are taken by block order.
    // Each thread owns a contiguous word range; ties are ordered by a prefix over the range.
    const uint tau = cut[0];
    const uint left = cut[1];
    const uint needed = (count + 31u) / 32u;
    const uint per = (needed + 255u) / 256u;
    const uint w0 = tid * per;
    const uint w1 = min(needed, w0 + per);
    uint mine = 0u;
    for (uint w = w0; w < w1; ++w) {
        const uint stop = min(count, w * 32u + 32u);
        for (uint at = w * 32u; at < stop; ++at) {
            mine += as_type<uint>(row_scores[at]) == tau ? 1u : 0u;
        }
    }
    ties[tid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    const uint tv = ties[tid];
    uint tscan = tv;
    #pragma unroll
    for (uint off = 1u; off < 32u; off <<= 1u) {
        const uint src = lane >= off ? lane - off : 0u;
        const uint other = simd_shuffle(tscan, ushort(src));
        if (lane >= off) {
            tscan += other;
        }
    }
    if (lane == 31u) {
        cut[warp] = tscan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        uint ws = lane < 8u ? cut[lane] : 0u;
        #pragma unroll
        for (uint off = 1u; off < 8u; off <<= 1u) {
            const uint src = lane >= off ? lane - off : 0u;
            const uint other = simd_shuffle(ws, ushort(src));
            if (lane >= off && lane < 8u) {
                ws += other;
            }
        }
        if (lane < 8u) {
            cut[lane] = ws;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bases[tid] = tscan - tv + (warp > 0u ? cut[warp - 1u] : 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint taken = bases[tid];
    for (uint w = w0; w < w1; ++w) {
        uint bits = 0u;
        const uint stop = min(count, w * 32u + 32u);
        for (uint at = w * 32u; at < stop; ++at) {
            const uint key = as_type<uint>(row_scores[at]);
            bool selected = key > tau;
            if (key == tau) {
                selected = taken < left;
                ++taken;
            }
            bits |= selected ? (1u << (at & 31u)) : 0u;
        }
        bitmap[row * words + w] |= bits;
    }
}

// Union of each row group's selected blocks, one bit per block.
// p = [groups, rows, words, total_rows, rows_per_group]
kernel void qsa_group_masks(device const uint *bitmap [[buffer(0)]],
                            device uint *group_mask [[buffer(1)]],
                            device const uint *p [[buffer(2)]],
                            device const uint *lengths [[buffer(3)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint groups = p[0];
    const uint rows = p[1];
    const uint words = p[2];
    const uint total = p[3];
    const uint per_group = p[4];
    const uint row_base = p[5];
    if (group >= groups) {
        return;
    }
    const uint last_local = min((group + 1u) * per_group, rows) - 1u;
    const uint max_len = lengths[row_base + last_local];
    const uint active = min(words, (max_len + 127u) / 128u);
    for (uint w = tid; w < active; w += 256u) {
        uint any = 0u;
        for (uint r = 0u; r < per_group; ++r) {
            const uint row = group * per_group + r;
            if (row < rows && row < total) {
                any |= bitmap[row * words + w];
            }
        }
        group_mask[group * words + w] = any;
    }
}

// Selected-KV flash attention: 32 rows over 128-key tiles with a block bitmap.
// p = [head_dim, heads, kv_heads, kv_dim, qn_stride, q_width, gate_stride, rows,
//      ratio, words, row_base, group_base]
kernel void qsa_attn_sparse_rows(device float *query_in [[buffer(0)]],
                                 device float *gate_in [[buffer(1)]],
                                 device half *keys [[buffer(2)]],
                                 device half *values [[buffer(3)]],
                                 device float *out [[buffer(4)]],
                                 constant uint *p [[buffer(5)]],
                                 device const uint *lengths [[buffer(6)]],
                                 device const uint *bitmap [[buffer(7)]],
                                 device const uint *group_mask [[buffer(8)]],
                                 threadgroup float *scratch [[threadgroup(0)]],
                                 uint3 tgid [[threadgroup_position_in_grid]],
                                 uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr uint M = 32u;
    constexpr uint N = 128u;
    constexpr uint D = 256u;
    const uint head = tgid.y;
    const uint row_base = p[10];
    const uint group_base = p[11];
    const uint row0 = row_base + tgid.x * M;
    const uint heads = p[1];
    const uint kv_heads = p[2];
    const uint kv_dim = p[3];
    const uint q_stride = p[4];
    const uint gate_stride = p[6];
    const uint total_rows = p[7];
    const uint ratio = p[8];
    const uint words = p[9];
    const uint kv_head = head / (heads / kv_heads);
    const float scale = 1.0f / sqrt(float(D));
    threadgroup float *tile = scratch;
    threadgroup float *row_max = tile + M * N;
    threadgroup float *row_sum = row_max + M;
    threadgroup float *prev_scale = row_sum + M;
    threadgroup uint *row_len = reinterpret_cast<threadgroup uint *>(prev_scale + M);
    if (tp < M) {
        const uint row = row0 + tp;
        row_len[tp] = row < total_rows ? lengths[row] : 0u;
        row_max[tp] = -INFINITY;
        row_sum[tp] = 0.0f;
        prev_scale[tp] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint vrows = min(M, total_rows - row0);
    const uint max_len = vrows == 0u ? 0u : row_len[vrows - 1u];
    if (max_len == 0u) {
        return;
    }
    auto qt = tensor(query_in + row0 * q_stride + head * D,
                     dextents<int, 2>{int(D), int(M)}, array<int, 2>{1, int(q_stride)});
    auto q0 = qt.slice<D, M>(0, 0);
    constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> qk;
    auto st = tensor(tile, dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    auto s0 = st.slice<N, M>(0, 0);
    constexpr auto pv_desc = matmul2d_descriptor(M, D, N, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> pv;
    auto pt = tensor(tile, dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    auto p0 = pt.slice<N, M>(0, 0);
    auto first_v = tensor(values, dextents<int, 2>{int(D), int(N)},
                          array<int, 2>{1, int(kv_dim)});
    auto first_v0 = first_v.slice<D, N>(0, 0);
    auto running = pv.get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), float>();
    for (uint16_t i = 0u; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i)) {
            running[i] = 0.0f;
        }
    }
    const uint row = tp >> 2u;
    const uint part = tp & 3u;
    threadgroup float4 *row_scores = reinterpret_cast<threadgroup float4 *>(tile + row * N);
    const uint end_tile = (max_len + N - 1u) / N;
    for (uint t = 0u; t < end_tile; ++t) {
        // One group word covers 32 blocks, which is one 128-key tile here.
        if (group_mask[(group_base + tgid.x) * words + t] == 0u) {
            continue;
        }
        const uint row_bits = bitmap[(tgid.x * 32u + row) * words + t];
        auto kt = tensor(keys + t * N * kv_dim + kv_head * D,
                         dextents<int, 2>{int(D), int(N)}, array<int, 2>{1, int(kv_dim)});
        auto k0 = kt.slice<D, N>(0, 0);
        auto scores = qk.get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        qk.run(q0, k0, scores);
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int limit = int(row_len[row]) - int(t * N);
        float logits[32];
        float tile_max = -INFINITY;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const uint run = r * 4u + part;
            float4 score = row_scores[run] * scale;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint key = run * 4u + j;
                const uint block = (t * N + key) / ratio;
                const bool picked = (row_bits >> (block & 31u)) & 1u;
                logits[r * 4u + j] = (int(key) < limit && picked) ? score[j] : -INFINITY;
                tile_max = max(tile_max, logits[r * 4u + j]);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        float correction = 1.0f;
        if (tile_max > -INFINITY) {
            const float next_max = max(row_max[row], tile_max);
            correction = exp(row_max[row] - next_max);
            float tile_sum = 0.0f;
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                float4 exponents;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    exponents[j] = exp(logits[r * 4u + j] - next_max);
                    tile_sum += exponents[j];
                }
                row_scores[r * 4u + part] = exponents;
            }
            tile_sum += simd_shuffle_xor(tile_sum, 1);
            tile_sum += simd_shuffle_xor(tile_sum, 2);
            if (part == 0u) {
                row_sum[row] = row_sum[row] * correction + tile_sum;
                row_max[row] = next_max;
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                row_scores[r * 4u + part] = float4(0.0f);
            }
        }
        if (part == 0u) {
            prev_scale[row] = correction;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0u; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) {
                continue;
            }
            const auto ids = running.get_multidimensional_index(i);
            running[i] *= prev_scale[ids[1]];
        }
        auto vt = tensor(values + t * N * kv_dim + kv_head * D,
                         dextents<int, 2>{int(D), int(N)}, array<int, 2>{1, int(kv_dim)});
        auto v0 = vt.slice<D, N>(0, 0);
        pv.run(p0, v0, running);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0u; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) {
            continue;
        }
        const auto ids = running.get_multidimensional_index(i);
        const uint m = uint(ids[1]);
        const uint d = uint(ids[0]);
        const uint row_at = row0 + m;
        if (row_at < total_rows) {
            const float gate = gate_in[row_at * gate_stride + head * D * 2u + D + d];
            out[row_at * q_stride + head * D + d] =
                running[i] / row_sum[m] / (1.0f + exp(-gate));
        }
    }
}

// Sixteen-row selected-KV flash tile: the union of sixteen rows' selections is
// smaller than 32 rows', so long contexts skip more key tiles.
// p = [head_dim, heads, kv_heads, kv_dim, qn_stride, q_width, gate_stride, rows,
//      ratio, words, row_base, group_base]
kernel void qsa_attn_sparse16_rows(device float *query_in [[buffer(0)]],
                                  device float *gate_in [[buffer(1)]],
                                  device half *keys [[buffer(2)]],
                                  device half *values [[buffer(3)]],
                                  device float *out [[buffer(4)]],
                                  constant uint *p [[buffer(5)]],
                                  device const uint *lengths [[buffer(6)]],
                                  device const uint *bitmap [[buffer(7)]],
                                  device const uint *group_mask [[buffer(8)]],
                                  device uint *guard [[buffer(9)]],
                                  threadgroup float *scratch [[threadgroup(0)]],
                                  uint3 tgid [[threadgroup_position_in_grid]],
                                  uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr uint M = 16u;
    constexpr uint N = 128u;
    constexpr uint D = 256u;
    const uint head = tgid.y;
    const uint row_base = p[10];
    const uint row0 = row_base + tgid.x * M;
    const uint heads = p[1];
    const uint kv_heads = p[2];
    const uint kv_dim = p[3];
    const uint q_stride = p[4];
    const uint gate_stride = p[6];
    const uint total_rows = p[7];
    const uint ratio = p[8];
    const uint words = p[9];
    const uint kv_head = head / (heads / kv_heads);
    const float scale = 1.0f / sqrt(float(D));
    threadgroup float *tile = scratch;
    threadgroup float *row_max = tile + M * N;
    threadgroup float *row_sum = row_max + M;
    threadgroup float *prev_scale = row_sum + M;
    threadgroup uint *row_len = reinterpret_cast<threadgroup uint *>(prev_scale + M);
    if (tp < M) {
        const uint row = row0 + tp;
        row_len[tp] = row < total_rows ? lengths[row] : 0u;
        row_max[tp] = -INFINITY;
        row_sum[tp] = 0.0f;
        prev_scale[tp] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint vrows = min(M, total_rows - row0);
    const uint max_len = vrows == 0u ? 0u : row_len[vrows - 1u];
    if (max_len == 0u) {
        return;
    }
    auto qt = tensor(query_in + row0 * q_stride + head * D,
                     dextents<int, 2>{int(D), int(M)}, array<int, 2>{1, int(q_stride)});
    auto q0 = qt.slice<D, M>(0, 0);
    constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<2>> qk;
    auto st = tensor(tile, dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    auto s0 = st.slice<N, M>(0, 0);
    constexpr auto pv_desc = matmul2d_descriptor(M, D, N, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<2>> pv;
    auto pt = tensor(tile, dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    auto p0 = pt.slice<N, M>(0, 0);
    auto first_v = tensor(values, dextents<int, 2>{int(D), int(N)},
                          array<int, 2>{1, int(kv_dim)});
    auto first_v0 = first_v.slice<D, N>(0, 0);
    auto running = pv.get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), float>();
    for (uint16_t i = 0u; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i)) {
            running[i] = 0.0f;
        }
    }
    const uint row = tp >> 2u;
    const uint part = tp & 3u;
    threadgroup float4 *row_scores = reinterpret_cast<threadgroup float4 *>(tile + row * N);
    const uint end_tile = (max_len + N - 1u) / N;
    for (uint t = 0u; t < end_tile; ++t) {
        // The group word covers the 32 blocks of this 128-key tile.
        if (group_mask[tgid.x * words + t] == 0u) {
            continue;
        }
        const uint row_bits = bitmap[(tgid.x * M + row) * words + t];
        auto kt = tensor(keys + t * N * kv_dim + kv_head * D,
                         dextents<int, 2>{int(D), int(N)}, array<int, 2>{1, int(kv_dim)});
        auto k0 = kt.slice<D, N>(0, 0);
        auto scores = qk.get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        qk.run(q0, k0, scores);
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int limit = int(row_len[row]) - int(t * N);
        float logits[32];
        float tile_max = -INFINITY;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const uint run = r * 4u + part;
            float4 score = row_scores[run] * scale;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint key = run * 4u + j;
                const uint block = (t * N + key) / ratio;
                const bool picked = (row_bits >> (block & 31u)) & 1u;
                logits[r * 4u + j] = (int(key) < limit && picked) ? score[j] : -INFINITY;
                tile_max = max(tile_max, logits[r * 4u + j]);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        float correction = 1.0f;
        if (tile_max > -INFINITY) {
            const float next_max = max(row_max[row], tile_max);
            correction = exp(row_max[row] - next_max);
            float tile_sum = 0.0f;
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                float4 exponents;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    exponents[j] = exp(logits[r * 4u + j] - next_max);
                    tile_sum += exponents[j];
                }
                row_scores[r * 4u + part] = exponents;
            }
            tile_sum += simd_shuffle_xor(tile_sum, 1);
            tile_sum += simd_shuffle_xor(tile_sum, 2);
            if (part == 0u) {
                row_sum[row] = row_sum[row] * correction + tile_sum;
                row_max[row] = next_max;
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                row_scores[r * 4u + part] = float4(0.0f);
            }
        }
        if (part == 0u) {
            prev_scale[row] = correction;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0u; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) {
                continue;
            }
            const auto ids = running.get_multidimensional_index(i);
            running[i] *= prev_scale[ids[1]];
        }
        auto vt = tensor(values + t * N * kv_dim + kv_head * D,
                         dextents<int, 2>{int(D), int(N)}, array<int, 2>{1, int(kv_dim)});
        auto v0 = vt.slice<D, N>(0, 0);
        pv.run(p0, v0, running);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0u; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) {
            continue;
        }
        const auto ids = running.get_multidimensional_index(i);
        const uint m = uint(ids[1]);
        const uint d = uint(ids[0]);
        const uint row_at = row0 + m;
        if (row_at < total_rows) {
            const float gate = gate_in[row_at * gate_stride + head * D * 2u + D + d];
            const float denom = row_sum[m];
            const float value = running[i] / denom / (1.0f + exp(-gate));
            out[row_at * q_stride + head * D + d] = value;
            if (!isfinite(value)) {
                guard[row_at * 4u] = head;
                guard[row_at * 4u + 1u] = d;
                guard[row_at * 4u + 2u] = denom == 0.0f ? 1u : 2u;
            }
        }
    }
}

// Per-row sparse attention: one threadgroup per chunk row and query head.
// Blocks compact in bitmap order, so two runs sum in the same order.
// p = [dim, heads, kv_heads, kv_dim, q_stride, gate_stride, rows, ratio, words, row_base]
kernel void qsa_attn_gather_rows(device const float *q_in [[buffer(0)]],
                                 device const half *keys [[buffer(1)]],
                                 device const half *values [[buffer(2)]],
                                 device const uint *lengths [[buffer(3)]],
                                 device const uint *bitmap [[buffer(4)]],
                                 device const float *gate_in [[buffer(5)]],
                                 device float *out [[buffer(6)]],
                                 constant uint *p [[buffer(7)]],
                                 threadgroup float *scores [[threadgroup(0)]],
                                 uint3 tgid [[threadgroup_position_in_grid]],
                                 uint tp [[thread_index_in_threadgroup]]) {
    constexpr uint CAP = 2064u;
    threadgroup uint blocks[1024];
    threadgroup uint counts[256];
    threadgroup uint bases[256];
    threadgroup float red[8];
    threadgroup float qbuf[512];
    const uint dim = p[0];
    const uint heads = p[1];
    const uint kv_heads = p[2];
    const uint kv_dim = p[3];
    const uint q_stride = p[4];
    const uint gate_stride = p[5];
    const uint rows = p[6];
    const uint ratio = p[7];
    const uint words = p[8];
    const uint bit = tgid.x;
    const uint row = p[9] + bit;
    if (row >= rows) {
        return;
    }
    const uint head = tgid.y;
    const uint kv_head = head / (heads / kv_heads);
    const uint length = lengths[row];
    // Compact the row's selected blocks in bitmap order.
    const uint per = (words + 255u) / 256u;
    const uint w0 = tp * per;
    const uint w1 = min(words, w0 + per);
    uint mine = 0u;
    for (uint w = w0; w < w1; ++w) {
        mine += popcount(bitmap[bit * words + w]);
    }
    counts[tp] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tp == 0u) {
        uint acc = 0u;
        for (uint i = 0u; i < 256u; ++i) {
            bases[i] = acc;
            acc += counts[i];
        }
        counts[0] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total = counts[0];
    uint at = bases[tp];
    for (uint w = w0; w < w1; ++w) {
        uint bits = bitmap[bit * words + w];
        while (bits != 0u) {
            if (at < 1024u) {
                blocks[at] = w * 32u + uint(ctz(bits));
            }
            ++at;
            bits &= bits - 1u;
        }
    }
    const uint lane = tp & 31u;
    const uint warp = tp >> 5u;
    device const float *qrow = q_in + row * q_stride + head * dim;
    if (tp < dim) {
        qbuf[tp] = qrow[tp];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nblocks = min(min(total, 1024u), CAP / ratio);
    const uint nkeys = nblocks * ratio;
    if (nkeys == 0u) {
        return;
    }
    const float scale = 1.0f / sqrt(float(dim));
    // Eight warps each score one key at a time, lanes covering the head dim.
    float lmax = -INFINITY;
    for (uint i = warp; i < nkeys; i += 8u) {
        const uint key = blocks[i / ratio] * ratio + i % ratio;
        float score = -INFINITY;
        if (key < length) {
            device const half *krow = keys + key * kv_dim + kv_head * dim;
            float total = 0.0f;
            if ((dim & 3u) == 0u) {
                const uint quads = dim >> 2u;
                for (uint base = 0u; base < quads; base += 32u) {
                    const uint q = base + lane;
                    if (q < quads) {
                        const float4 qv = reinterpret_cast<threadgroup const float4 *>(qbuf)[q];
                        const uint d = q * 4u;
                        const float4 kv = float4(float(krow[d]), float(krow[d + 1u]),
                                                 float(krow[d + 2u]), float(krow[d + 3u]));
                        total += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                    }
                }
            } else {
                for (uint d = lane; d < dim; d += 32u) {
                    total += qbuf[d] * float(krow[d]);
                }
            }
            score = simd_sum(total) * scale;
        }
        if (lane == 0u) {
            scores[i] = score;
            lmax = max(lmax, score);
        }
    }
    if (lane == 0u) {
        red[warp] = lmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tp == 0u) {
        float top = -INFINITY;
        for (uint w = 0u; w < 8u; ++w) {
            top = max(top, red[w]);
        }
        red[0] = top;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float top = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Softmax weights over the selected keys.
    float lsum = 0.0f;
    for (uint i = tp; i < nkeys; i += 256u) {
        const float e = exp(scores[i] - top);
        scores[i] = e;
        lsum += e;
    }
    const float warp_sum = simd_sum(lsum);
    if (lane == 0u) {
        red[warp] = warp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tp == 0u) {
        float sum = 0.0f;
        for (uint w = 0u; w < 8u; ++w) {
            sum += red[w];
        }
        red[0] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float denom = red[0];
    if (tp < dim) {
        // Unroll keys so several value loads stay in flight per thread.
        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        const uint stride = kv_dim;
        uint i = 0u;
        for (; i + 4u <= nkeys; i += 4u) {
            const uint k0 = blocks[i / ratio] * ratio + i % ratio;
            const uint k1 = blocks[(i + 1u) / ratio] * ratio + (i + 1u) % ratio;
            const uint k2 = blocks[(i + 2u) / ratio] * ratio + (i + 2u) % ratio;
            const uint k3 = blocks[(i + 3u) / ratio] * ratio + (i + 3u) % ratio;
            if (k0 < length) {
                a0 = fma(scores[i], float(values[k0 * stride + kv_head * dim + tp]), a0);
            }
            if (k1 < length) {
                a1 = fma(scores[i + 1u], float(values[k1 * stride + kv_head * dim + tp]), a1);
            }
            if (k2 < length) {
                a2 = fma(scores[i + 2u], float(values[k2 * stride + kv_head * dim + tp]), a2);
            }
            if (k3 < length) {
                a3 = fma(scores[i + 3u], float(values[k3 * stride + kv_head * dim + tp]), a3);
            }
        }
        for (; i < nkeys; ++i) {
            const uint key = blocks[i / ratio] * ratio + i % ratio;
            if (key < length) {
                a0 = fma(scores[i], float(values[key * stride + kv_head * dim + tp]), a0);
            }
        }
        const float acc = (a0 + a1) + (a2 + a3);
        const float gate = gate_in[row * gate_stride + head * dim * 2u + dim + tp];
        out[row * q_stride + head * dim + tp] = acc / denom / (1.0f + exp(-gate));
    }
}

// Split-key QSA attention for single-token decode: one threadgroup per KV head
// and key chunk, sharing each key/value row across the eight query heads.
// p = [dim, heads, kv_heads, kv_dim, q_stride, gate_stride, rows, ratio, words, row_base, chunks]
kernel void qsa_attn_gather_split(device const float *q_in [[buffer(0)]],
                                  device const half *keys [[buffer(1)]],
                                  device const half *values [[buffer(2)]],
                                  device const uint *lengths [[buffer(3)]],
                                  device const uint *bitmap [[buffer(4)]],
                                  device float *partial_out [[buffer(5)]],
                                  device float *partial_stats [[buffer(6)]],
                                  constant uint *p [[buffer(7)]],
                                  threadgroup uchar *raw [[threadgroup(0)]],
                                  uint3 tgid [[threadgroup_position_in_grid]],
                                  uint tp [[thread_index_in_threadgroup]]) {
    constexpr uint CHUNKS = 32u;
    constexpr uint MAX_KEYS = 72u;
    const uint dim = p[0];
    const uint heads = p[1];
    const uint kv_dim = p[3];
    const uint q_stride = p[4];
    const uint rows = p[6];
    const uint ratio = p[7];
    const uint words = p[8];
    const uint chunk = tgid.x;
    const uint kv_head = tgid.y;
    const uint row = p[9] + tgid.z;
    if (row >= rows || dim != 256u) {
        return;
    }
    const uint lane = tp & 31u;
    const uint warp = tp >> 5u;
    threadgroup uint *counts = reinterpret_cast<threadgroup uint *>(raw);
    threadgroup uint *bases = counts + 256u;
    threadgroup uint *mykeys = bases + 256u;
    threadgroup float *scores = reinterpret_cast<threadgroup float *>(mykeys + MAX_KEYS);
    const uint length = lengths[row];
    const uint per = (words + 255u) / 256u;
    const uint w0 = tp * per;
    const uint w1 = min(words, w0 + per);
    uint mine = 0u;
    for (uint w = w0; w < w1; ++w) {
        mine += popcount(bitmap[row * words + w]);
    }
    counts[tp] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tp == 0u) {
        uint acc = 0u;
        for (uint i = 0u; i < 256u; ++i) {
            bases[i] = acc;
            acc += counts[i];
        }
        counts[0] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total = min(min(counts[0], 1024u), 2064u / ratio);
    const uint begin = (total * chunk) / CHUNKS;
    const uint end = (total * (chunk + 1u)) / CHUNKS;
    const uint nkeys = (end - begin) * ratio;
    if (nkeys == 0u) {
        if (warp == 0u && lane == 0u) {
            #pragma unroll
            for (uint h = 0u; h < 8u; ++h) {
                const uint head = kv_head * 8u + h;
                const uint at = ((chunk * rows + row) * heads + head) * 2u;
                partial_stats[at] = -INFINITY;
                partial_stats[at + 1u] = 0.0f;
            }
        }
        return;
    }
    uint at = bases[tp];
    for (uint w = w0; w < w1; ++w) {
        uint bits = bitmap[row * words + w];
        while (bits != 0u) {
            const uint block = w * 32u + uint(ctz(bits));
            if (at >= begin && at < end) {
                const uint base = (at - begin) * ratio;
                for (uint r = 0u; r < ratio; ++r) {
                    if (base + r < MAX_KEYS) {
                        mykeys[base + r] = block * ratio + r;
                    }
                }
            }
            ++at;
            bits &= bits - 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Two warp groups cover four heads each; four key lanes split the chunk.
    const uint head_group = warp >> 2u;
    const uint key_lane = warp & 3u;
    const uint head0 = kv_head * 8u + head_group * 4u;
    const uint lane4 = lane * 4u;
    const uint qrow = row * q_stride + head0 * dim + lane4;
    float q00 = q_in[qrow];
    float q01 = q_in[qrow + 1u];
    float q02 = q_in[qrow + 2u];
    float q03 = q_in[qrow + 3u];
    float q04 = q_in[qrow + 128u];
    float q05 = q_in[qrow + 129u];
    float q06 = q_in[qrow + 130u];
    float q07 = q_in[qrow + 131u];
    float q10 = q_in[qrow + dim];
    float q11 = q_in[qrow + dim + 1u];
    float q12 = q_in[qrow + dim + 2u];
    float q13 = q_in[qrow + dim + 3u];
    float q14 = q_in[qrow + dim + 128u];
    float q15 = q_in[qrow + dim + 129u];
    float q16 = q_in[qrow + dim + 130u];
    float q17 = q_in[qrow + dim + 131u];
    float q20 = q_in[qrow + 2u * dim];
    float q21 = q_in[qrow + 2u * dim + 1u];
    float q22 = q_in[qrow + 2u * dim + 2u];
    float q23 = q_in[qrow + 2u * dim + 3u];
    float q24 = q_in[qrow + 2u * dim + 128u];
    float q25 = q_in[qrow + 2u * dim + 129u];
    float q26 = q_in[qrow + 2u * dim + 130u];
    float q27 = q_in[qrow + 2u * dim + 131u];
    float q30 = q_in[qrow + 3u * dim];
    float q31 = q_in[qrow + 3u * dim + 1u];
    float q32 = q_in[qrow + 3u * dim + 2u];
    float q33 = q_in[qrow + 3u * dim + 3u];
    float q34 = q_in[qrow + 3u * dim + 128u];
    float q35 = q_in[qrow + 3u * dim + 129u];
    float q36 = q_in[qrow + 3u * dim + 130u];
    float q37 = q_in[qrow + 3u * dim + 131u];
    const float scale = 1.0f / sqrt(float(dim));
    for (uint i = key_lane; i < nkeys; i += 4u) {
        const uint key = mykeys[i];
        float score0 = -INFINITY;
        float score1 = -INFINITY;
        float score2 = -INFINITY;
        float score3 = -INFINITY;
        if (key < length) {
            device const half *krow = keys + key * kv_dim + kv_head * dim;
            const uint at = lane * 4u;
            const float4 ka = float4(float(krow[at]), float(krow[at + 1u]),
                                     float(krow[at + 2u]), float(krow[at + 3u]));
            const float4 kb = float4(float(krow[at + 128u]), float(krow[at + 129u]),
                                     float(krow[at + 130u]), float(krow[at + 131u]));
            float s0 = q00 * ka.x + q01 * ka.y + q02 * ka.z + q03 * ka.w;
            s0 += q04 * kb.x + q05 * kb.y + q06 * kb.z + q07 * kb.w;
            float s1 = q10 * ka.x + q11 * ka.y + q12 * ka.z + q13 * ka.w;
            s1 += q14 * kb.x + q15 * kb.y + q16 * kb.z + q17 * kb.w;
            float s2 = q20 * ka.x + q21 * ka.y + q22 * ka.z + q23 * ka.w;
            s2 += q24 * kb.x + q25 * kb.y + q26 * kb.z + q27 * kb.w;
            float s3 = q30 * ka.x + q31 * ka.y + q32 * ka.z + q33 * ka.w;
            s3 += q34 * kb.x + q35 * kb.y + q36 * kb.z + q37 * kb.w;
            score0 = simd_sum(s0) * scale;
            score1 = simd_sum(s1) * scale;
            score2 = simd_sum(s2) * scale;
            score3 = simd_sum(s3) * scale;
        }
        if (lane == 0u) {
            const uint at = head_group * 4u * MAX_KEYS + i;
            scores[at] = score0;
            scores[at + MAX_KEYS] = score1;
            scores[at + 2u * MAX_KEYS] = score2;
            scores[at + 3u * MAX_KEYS] = score3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Chunk-local softmax per warp head, stored normalized in scores.
    {
        const uint n = nkeys;
        float lm = -INFINITY;
        for (uint i = lane; i < n; i += 32u) {
            lm = max(lm, scores[warp * MAX_KEYS + i]);
        }
        const float top = simd_max(lm);
        float sum = 0.0f;
        for (uint i = lane; i < n; i += 32u) {
            const float e = isfinite(top) ? exp(scores[warp * MAX_KEYS + i] - top) : 0.0f;
            scores[warp * MAX_KEYS + i] = e;
            sum += e;
        }
        const float total_sum = simd_sum(sum);
        const float inv = total_sum > 0.0f ? 1.0f / total_sum : 0.0f;
        for (uint i = lane; i < n; i += 32u) {
            scores[warp * MAX_KEYS + i] *= inv;
        }
        if (lane == 0u) {
            const uint head = kv_head * 8u + warp;
            const uint atst = ((chunk * rows + row) * heads + head) * 2u;
            partial_stats[atst] = total_sum > 0.0f ? top : -INFINITY;
            partial_stats[atst + 1u] = total_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Values are loaded once per key and feed every query head in the group.
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float a4 = 0.0f;
    float a5 = 0.0f;
    float a6 = 0.0f;
    float a7 = 0.0f;
    uint i = 0u;
    for (; i + 4u <= nkeys; i += 4u) {
        const uint k0 = mykeys[i];
        const uint k1 = mykeys[i + 1u];
        const uint k2 = mykeys[i + 2u];
        const uint k3 = mykeys[i + 3u];
        const float v0 = k0 < length ? float(values[k0 * kv_dim + kv_head * dim + tp]) : 0.0f;
        const float v1 = k1 < length ? float(values[k1 * kv_dim + kv_head * dim + tp]) : 0.0f;
        const float v2 = k2 < length ? float(values[k2 * kv_dim + kv_head * dim + tp]) : 0.0f;
        const float v3 = k3 < length ? float(values[k3 * kv_dim + kv_head * dim + tp]) : 0.0f;
        const uint s0 = i;
        const uint s1 = MAX_KEYS + i;
        const uint s2 = 2u * MAX_KEYS + i;
        const uint s3 = 3u * MAX_KEYS + i;
        const uint s4 = 4u * MAX_KEYS + i;
        const uint s5 = 5u * MAX_KEYS + i;
        const uint s6 = 6u * MAX_KEYS + i;
        const uint s7 = 7u * MAX_KEYS + i;
        a0 = fma(scores[s0], v0, fma(scores[s0 + 1u], v1, fma(scores[s0 + 2u], v2, fma(scores[s0 + 3u], v3, a0))));
        a1 = fma(scores[s1], v0, fma(scores[s1 + 1u], v1, fma(scores[s1 + 2u], v2, fma(scores[s1 + 3u], v3, a1))));
        a2 = fma(scores[s2], v0, fma(scores[s2 + 1u], v1, fma(scores[s2 + 2u], v2, fma(scores[s2 + 3u], v3, a2))));
        a3 = fma(scores[s3], v0, fma(scores[s3 + 1u], v1, fma(scores[s3 + 2u], v2, fma(scores[s3 + 3u], v3, a3))));
        a4 = fma(scores[s4], v0, fma(scores[s4 + 1u], v1, fma(scores[s4 + 2u], v2, fma(scores[s4 + 3u], v3, a4))));
        a5 = fma(scores[s5], v0, fma(scores[s5 + 1u], v1, fma(scores[s5 + 2u], v2, fma(scores[s5 + 3u], v3, a5))));
        a6 = fma(scores[s6], v0, fma(scores[s6 + 1u], v1, fma(scores[s6 + 2u], v2, fma(scores[s6 + 3u], v3, a6))));
        a7 = fma(scores[s7], v0, fma(scores[s7 + 1u], v1, fma(scores[s7 + 2u], v2, fma(scores[s7 + 3u], v3, a7))));
    }
    for (; i < nkeys; ++i) {
        const uint key = mykeys[i];
        const float v = key < length ? float(values[key * kv_dim + kv_head * dim + tp]) : 0.0f;
        a0 = fma(scores[i], v, a0);
        a1 = fma(scores[MAX_KEYS + i], v, a1);
        a2 = fma(scores[2u * MAX_KEYS + i], v, a2);
        a3 = fma(scores[3u * MAX_KEYS + i], v, a3);
        a4 = fma(scores[4u * MAX_KEYS + i], v, a4);
        a5 = fma(scores[5u * MAX_KEYS + i], v, a5);
        a6 = fma(scores[6u * MAX_KEYS + i], v, a6);
        a7 = fma(scores[7u * MAX_KEYS + i], v, a7);
    }
    const uint base = ((chunk * rows + row) * heads + kv_head * 8u) * dim + tp;
    partial_out[base] = a0;
    partial_out[base + dim] = a1;
    partial_out[base + 2u * dim] = a2;
    partial_out[base + 3u * dim] = a3;
    partial_out[base + 4u * dim] = a4;
    partial_out[base + 5u * dim] = a5;
    partial_out[base + 6u * dim] = a6;
    partial_out[base + 7u * dim] = a7;
}

// Merges the split-key softmax partials and applies the output gate.
// p = [dim, heads, kv_heads, q_stride, gate_stride, rows, chunks, ratio, words, row_base]
kernel void qsa_attn_merge_rows(device const float *gate_in [[buffer(0)]],
                                device const float *partial_out [[buffer(1)]],
                                device const float *partial_stats [[buffer(2)]],
                                device float *out [[buffer(3)]],
                                constant uint *p [[buffer(4)]],
                                uint3 tgid [[threadgroup_position_in_grid]],
                                uint tp [[thread_index_in_threadgroup]]) {
    const uint CHUNKS = max(1u, p[6]);
    const uint dim = p[0];
    const uint heads = p[1];
    const uint q_stride = p[3];
    const uint gate_stride = p[4];
    const uint rows = p[5];
    const uint row = p[9] + tgid.x;
    const uint head = tgid.y;
    if (row >= rows) {
        return;
    }
    threadgroup float weights[32];
    threadgroup float denom[1];
    if (tp == 0u) {
        float top = -INFINITY;
        for (uint c = 0u; c < CHUNKS; ++c) {
            const float m = partial_stats[((c * rows + row) * heads + head) * 2u];
            top = max(top, m);
        }
        float sum = 0.0f;
        for (uint c = 0u; c < CHUNKS; ++c) {
            const uint atst = ((c * rows + row) * heads + head) * 2u;
            const float m = partial_stats[atst];
            const float s = partial_stats[atst + 1u];
            const float w = isfinite(m) && s > 0.0f ? exp(m - top) * s : 0.0f;
            weights[c] = w;
            sum += w;
        }
        denom[0] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tp < dim) {
        float total = 0.0f;
        for (uint c = 0u; c < CHUNKS; ++c) {
            const uint oat = ((c * rows + row) * heads + head) * dim + tp;
            total = fma(weights[c], partial_out[oat], total);
        }
        const float gate = gate_in[row * gate_stride + head * dim * 2u + dim + tp];
        const float d = denom[0];
        out[row * q_stride + head * dim + tp] = d > 0.0f ? total / d / (1.0f + exp(-gate)) : 0.0f;
    }
}
