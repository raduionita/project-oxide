#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Verify-tree helpers: row masks are bit per tree row, parents before children.
inline uint tree_path_row(uint ancestors, uint depth) {
    for (uint i = 0u; i < depth; ++i) {
        ancestors &= ancestors - 1u;
    }
    return ctz(ancestors);
}

inline float tree_group_sum(float value, threadgroup float *shared, uint tid, uint lsize) {
    value = simd_sum(value);
    if ((tid & 31u) == 0u) {
        shared[tid >> 5u] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < lsize / 32u; ++i) {
        total += shared[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// GDN convolution along tree paths; reads the state, never advances it.
// p = [channels, taps, history, head_dim, key_heads, value_heads, rows, scale_q, scale_k]
kernel void q4_gdn_conv_scan_tree(device const float *qkv [[buffer(0)]],
                                  device const float *weight [[buffer(1)]],
                                  device const float *state [[buffer(2)]],
                                  device float *conv_out [[buffer(3)]],
                                  device float *q2 [[buffer(4)]],
                                  device float *k2 [[buffer(5)]],
                                  device const uint *ancestors [[buffer(6)]],
                                  device const uint *depths [[buffer(7)]],
                                  constant uint *p [[buffer(8)]],
                                  uint tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lsize [[threads_per_threadgroup]]) {
    threadgroup float shared[32];
    const uint channels = p[0];
    const uint taps = p[1];
    const uint history = p[2];
    const uint head_dim = p[3];
    const uint key_heads = p[4];
    const uint value_heads = p[5];
    const uint rows = p[6];
    const uint groups = key_heads * 2u + value_heads;
    const uint row = tgid / groups;
    if (row >= rows) {
        return;
    }
    const uint at = tgid - row * groups;
    const uint part = at / key_heads;
    const uint head = at - part * key_heads;
    const uint channel = part * key_heads * head_dim + head * head_dim + tid;
    const uint path = ancestors[row];
    const uint depth = depths[row];
    float sum = weight[channel * taps + taps - 1u] * qkv[row * channels + channel];
    for (uint lag = 1u; lag < taps; ++lag) {
        const float value = lag <= depth
            ? qkv[tree_path_row(path, depth - lag) * channels + channel]
            : state[(history + depth - lag) * channels + channel];
        sum += weight[channel * taps + (taps - 1u - lag)] * value;
    }
    const float value = sum / (1.0f + exp(-sum));
    conv_out[row * channels + channel] = value;
    if (part < 2u) {
        const float scale = as_type<float>(p[7u + part]);
        const float norm = scale * rsqrt(tree_group_sum(value * value, shared, tid, lsize) + 1e-6f);
        const uint target = row * key_heads * head_dim + head * head_dim + tid;
        if (part == 0u) {
            q2[target] = value * norm;
        } else {
            k2[target] = value * norm;
        }
    }
}

// Per value head and row: path coefficients and the transformed query tail.
// p = [key_heads, value_heads, key_dim, group, ab_ld, rows]
kernel void q4_gdn_transform_tree(device const float *q2 [[buffer(0)]],
                                  device const float *k2 [[buffer(1)]],
                                  device const float *a [[buffer(2)]],
                                  device const float *b [[buffer(3)]],
                                  device const float *a_log [[buffer(4)]],
                                  device const float *dt_bias [[buffer(5)]],
                                  device const uint *ancestors [[buffer(6)]],
                                  device float *tz [[buffer(7)]],
                                  device float *tc [[buffer(8)]],
                                  constant uint *p [[buffer(9)]],
                                  uint tgid [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
    const uint key_heads = p[0];
    const uint value_heads = p[1];
    const uint key_dim = p[2];
    const uint group = p[3];
    const uint ab_ld = p[4];
    const uint rows = p[5];
    const uint row = tgid / value_heads;
    const uint head = tgid - row * value_heads;
    if (row >= rows) {
        return;
    }
    const uint key_head = head / group;
    const uint dims = key_dim / 32u;
    const uint key_width = key_heads * key_dim;
    float z[4];
    device const float *qrow = q2 + row * key_width + key_head * key_dim + lane * dims;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        z[i] = i < dims ? qrow[i] : 0.0f;
    }
    device float *coeff = tc + (row * value_heads + head) * rows;
    for (uint j = lane; j < rows; j += 32u) {
        coeff[j] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask = ancestors[row];
    while (mask != 0u) {
        const uint uj = 31u - clz(mask);
        mask ^= 1u << uj;
        device const float *krow = k2 + uj * key_width + key_head * key_dim + lane * dims;
        const float beta = 1.0f / (1.0f + exp(-b[uj * ab_ld + head]));
        const float sp = a[uj * ab_ld + head] + dt_bias[head];
        const float softplus = sp > 20.0f ? sp : log(1.0f + exp(sp));
        const float decay = exp(-exp(a_log[head]) * softplus);
        float product = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            if (i < dims) {
                product += krow[i] * z[i];
            }
        }
        const float c = beta * simd_sum(product);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            if (i < dims) {
                z[i] = decay * (z[i] - c * krow[i]);
            }
        }
        if (lane == 0u) {
            coeff[uj] = c;
        }
    }
    device float *zrow = tz + (row * value_heads + head) * key_dim + lane * dims;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        if (i < dims) {
            zrow[i] = z[i];
        }
    }
}

// Tree outputs from the base GDN state using path coefficients.
// p = [key_dim, value_dim, key_heads, value_heads, key_width, rows, chunk, rows_per_group]
kernel void q4_gdn_scan_tree(device const float *tz [[buffer(0)]],
                             device const float *tc [[buffer(1)]],
                             device const float *conv_out [[buffer(2)]],
                             device const float *state [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             device const uint *ancestors [[buffer(5)]],
                             constant uint *p [[buffer(6)]],
                             uint3 tgid3 [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint tgid = tgid3.x;
    const uint key_dim = p[0];
    const uint value_dim = p[1];
    const uint key_heads = p[2];
    const uint value_heads = p[3];
    const uint key_width = p[4];
    const uint rows = p[5];
    const uint chunk = p[6];
    const uint rows_per = p[7];
    const uint r_start = tgid3.y * rows_per;
    const uint r_end = min(r_start + rows_per, rows);
    const uint parts = key_dim / chunk;
    const uint chunks = value_dim / chunk;
    const uint head = tgid / chunks;
    const uint chunk_idx = tgid - head * chunks;
    const uint local = tid % chunk;
    const uint part = tid / chunk;
    const uint lane = chunk_idx * chunk + local;
    const uint begin = part * chunk;
    const uint conv_dim = 2u * key_width + value_heads * value_dim;
    const uint vbase = 2u * key_width + head * value_dim;
    threadgroup float partial[1024];
    device const float *matrix = state + head * key_dim * value_dim;
    float rows_s[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        rows_s[i] = matrix[(begin + i) * value_dim + lane];
    }
    const uint count = r_end - r_start;
    for (uint r = r_start; r < r_end; ++r) {
        device const float *z = tz + (r * value_heads + head) * key_dim + begin;
        float dot = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            dot += rows_s[i] * z[i];
        }
        partial[((r - r_start) * 4u + part) * chunk + local] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint slot = part; slot < count; slot += 4u) {
        const uint r = r_start + slot;
        const uint bank = slot * 4u * chunk;
        float total = partial[bank + local];
        for (uint at = 1u; at < parts; ++at) {
            total += partial[bank + at * chunk + local];
        }
        uint mask = ancestors[r];
        device const float *coeff = tc + (r * value_heads + head) * rows;
        while (mask != 0u) {
            const uint j = ctz(mask);
            mask &= mask - 1u;
            total += coeff[j] * conv_out[j * conv_dim + vbase + lane];
        }
        out[(r * value_heads + head) * value_dim + lane] = total;
    }
}

// Advances one layer's convolution history along an accepted path.
// p = [channels, history]
kernel void q4_gdn_conv_advance_path(device const float *qkv [[buffer(0)]],
                                     device float *state [[buffer(1)]],
                                     device const uint *path [[buffer(2)]],
                                     constant uint *p [[buffer(3)]],
                                     uint tid [[thread_position_in_grid]]) {
    const uint channels = p[0];
    const uint history = p[1];
    if (tid >= channels) {
        return;
    }
    const uint len = path[0];
    for (uint j = 0u; j < history; ++j) {
        const int source = int(len) - int(history) + int(j);
        state[j * channels + tid] = source < 0
            ? state[uint(source + int(history)) * channels + tid]
            : qkv[path[1u + uint(source)] * channels + tid];
    }
}

// Recomputes conv outputs and normalized q/k rows along an accepted path.
// p = [channels, taps, history, head_dim, key_heads, value_heads, scale_q, scale_k]
kernel void q4_gdn_conv_scan_path(device const float *qkv [[buffer(0)]],
                                  device const float *weight [[buffer(1)]],
                                  device const float *state [[buffer(2)]],
                                  device float *conv_out [[buffer(3)]],
                                  device float *q2 [[buffer(4)]],
                                  device float *k2 [[buffer(5)]],
                                  device const uint *path [[buffer(6)]],
                                  constant uint *p [[buffer(7)]],
                                  uint tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lsize [[threads_per_threadgroup]]) {
    threadgroup float shared[32];
    const uint channels = p[0];
    const uint taps = p[1];
    const uint history = p[2];
    const uint head_dim = p[3];
    const uint key_heads = p[4];
    const uint value_heads = p[5];
    const uint groups = key_heads * 2u + value_heads;
    const uint row = tgid / groups;
    const uint len = path[0];
    if (row >= len) {
        return;
    }
    const uint at = tgid - row * groups;
    const uint part = at / key_heads;
    const uint head = at - part * key_heads;
    const uint channel = part * key_heads * head_dim + head * head_dim + tid;
    const uint slot = path[1u + row];
    float sum = weight[channel * taps + taps - 1u] * qkv[slot * channels + channel];
    for (uint lag = 1u; lag < taps; ++lag) {
        const float value = lag <= row
            ? qkv[path[1u + row - lag] * channels + channel]
            : state[(history + row - lag) * channels + channel];
        sum += weight[channel * taps + (taps - 1u - lag)] * value;
    }
    const float value = sum / (1.0f + exp(-sum));
    conv_out[row * channels + channel] = value;
    if (part < 2u) {
        const float scale = as_type<float>(p[6u + part]);
        const float norm = scale * rsqrt(tree_group_sum(value * value, shared, tid, lsize) + 1e-6f);
        const uint target = row * key_heads * head_dim + head * head_dim + tid;
        if (part == 0u) {
            q2[target] = value * norm;
        } else {
            k2[target] = value * norm;
        }
    }
}

// Folds an accepted path into the GDN recurrent state and advances conv history.
// p = [key_row, value_dim, group, unused, conv_dim, value_heads, beta_stride, chunk,
//      channels, history]
kernel void q4_gdn_commit_path(device const float *q [[buffer(0)]],
                               device const float *k [[buffer(1)]],
                               device const float *v [[buffer(2)]],
                               device const float *a [[buffer(3)]],
                               device const float *b [[buffer(4)]],
                               device const float *a_log [[buffer(5)]],
                               device const float *dt_bias [[buffer(6)]],
                               device float *state [[buffer(7)]],
                               device const uint *path [[buffer(8)]],
                               constant uint *p [[buffer(9)]],
                               device const float *qkv [[buffer(10)]],
                               device float *conv_state [[buffer(11)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint key_row = p[0];
    const uint value_dim = p[1];
    const uint group = p[2];
    const uint conv_dim = p[4];
    const uint beta_stride = p[6];
    const uint chunk = p[7];
    const uint channels = p[8];
    const uint history = p[9];
    const uint len = path[0];
    const uint chunks = value_dim / chunk;
    const uint head = tgid / chunks;
    const uint chunk_idx = tgid - head * chunks;
    const uint local = tid % chunk;
    const uint part = tid / chunk;
    const uint lane = chunk_idx * chunk + local;
    const uint begin = part * 32u;
    const uint gid = tgid * 128u + tid;
    if (gid < channels) {
        for (uint j = 0u; j < history; ++j) {
            const int source = int(len) - int(history) + int(j);
            conv_state[j * channels + gid] = source < 0
                ? conv_state[uint(source + int(history)) * channels + gid]
                : qkv[path[1u + uint(source)] * channels + gid];
        }
    }
    threadgroup float partial[256];
    const uint key_head = head / group;
    device float *matrix = state + head * 128u * value_dim;
    float rows[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        rows[i] = matrix[(begin + i) * value_dim + lane];
    }
    const uint slot = part * chunk + local;
    for (uint token = 0u; token < len; ++token) {
        const uint src = path[1u + token];
        const float beta = 1.0f / (1.0f + exp(-b[src * beta_stride + head]));
        const float sp = a[src * beta_stride + head] + dt_bias[head];
        const float softplus = sp > 20.0f ? sp : log(1.0f + exp(sp));
        const float decay = exp(-exp(a_log[head]) * softplus);
        device const float *kp = k + src * key_row + key_head * value_dim;
        device const float *vp = v + src * conv_dim + 2u * key_row + head * value_dim;
        float kv_mem = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            rows[i] *= decay;
            kv_mem += rows[i] * kp[begin + i];
        }
        const uint bank = (token & 1u) * 128u;
        partial[bank + slot] = kv_mem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = partial[bank + local];
        for (uint at = 1u; at < 4u; ++at) {
            total += partial[bank + at * chunk + local];
        }
        const float delta = (vp[lane] - total) * beta;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            rows[i] += kp[begin + i] * delta;
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        matrix[(begin + i) * value_dim + lane] = rows[i];
    }
}

kernel void q4_gdn_commit_path_layers(device const float *q [[buffer(0)]],
                               device const float *k [[buffer(1)]],
                               device const float *v [[buffer(2)]],
                               device const float *a [[buffer(3)]],
                               device const float *b [[buffer(4)]],
                               device const float *a_log [[buffer(5)]],
                               device const float *dt_bias [[buffer(6)]],
                               device float *state [[buffer(7)]],
                               device const uint *path [[buffer(8)]],
                               constant uint *p [[buffer(9)]],
                               device const float *qkv [[buffer(10)]],
                               device float *conv_state [[buffer(11)]],
                               uint tgid1 [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint groups = (p[1] / p[7]) * p[5];
    const uint layer = tgid1 / groups;
    const uint tgid = tgid1 - layer * groups;
    const uint tape_key_stride = p[10];
    const uint tape_ab_stride = p[11];
    const uint tape_qkv_stride = p[12];
    const uint feature_stride = p[13];
    const uint state_stride = p[14];
    const uint conv_stride = p[15];
    q += layer * tape_key_stride;
    k += layer * tape_key_stride;
    v += layer * tape_qkv_stride;
    a += layer * tape_ab_stride;
    b += layer * tape_ab_stride;
    a_log += layer * feature_stride;
    dt_bias += layer * feature_stride;
    state += layer * state_stride;
    qkv += layer * tape_qkv_stride;
    conv_state += layer * conv_stride;
    const uint key_row = p[0];
    const uint value_dim = p[1];
    const uint group = p[2];
    const uint conv_dim = p[4];
    const uint beta_stride = p[6];
    const uint chunk = p[7];
    const uint channels = p[8];
    const uint history = p[9];
    const uint len = path[0];
    const uint chunks = value_dim / chunk;
    const uint head = tgid / chunks;
    const uint chunk_idx = tgid - head * chunks;
    const uint local = tid % chunk;
    const uint part = tid / chunk;
    const uint lane = chunk_idx * chunk + local;
    const uint begin = part * 32u;
    const uint gid = tgid * 128u + tid;
    if (gid < channels) {
        for (uint j = 0u; j < history; ++j) {
            const int source = int(len) - int(history) + int(j);
            conv_state[j * channels + gid] = source < 0
                ? conv_state[uint(source + int(history)) * channels + gid]
                : qkv[path[1u + uint(source)] * channels + gid];
        }
    }
    threadgroup float partial[256];
    const uint key_head = head / group;
    device float *matrix = state + head * 128u * value_dim;
    float rows[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        rows[i] = matrix[(begin + i) * value_dim + lane];
    }
    const uint slot = part * chunk + local;
    for (uint token = 0u; token < len; ++token) {
        const uint src = path[1u + token];
        const float beta = 1.0f / (1.0f + exp(-b[src * beta_stride + head]));
        const float sp = a[src * beta_stride + head] + dt_bias[head];
        const float softplus = sp > 20.0f ? sp : log(1.0f + exp(sp));
        const float decay = exp(-exp(a_log[head]) * softplus);
        device const float *kp = k + src * key_row + key_head * value_dim;
        device const float *vp = v + src * conv_dim + 2u * key_row + head * value_dim;
        const float kp_lane = kp[begin + local];
        float kv_mem = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            rows[i] *= decay;
            kv_mem += rows[i] * simd_shuffle(kp_lane, ushort(i));
        }
        const uint bank = (token & 1u) * 128u;
        partial[bank + slot] = kv_mem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = partial[bank + local];
        for (uint at = 1u; at < 4u; ++at) {
            total += partial[bank + at * chunk + local];
        }
        const float delta = (vp[lane] - total) * beta;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            rows[i] += simd_shuffle(kp_lane, ushort(i)) * delta;
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        matrix[(begin + i) * value_dim + lane] = rows[i];
    }
}

// PLE convolution along tree paths; state stays untouched until commit.
// p = [wide, hidden, taps, dilation, history, rows]
kernel void q4_ple_conv_tree_rows(device const float *gated [[buffer(0)]],
                                  device const float *rms [[buffer(1)]],
                                  device const float *norm_conv [[buffer(2)]],
                                  device const float *weight [[buffer(3)]],
                                  device const float *state [[buffer(4)]],
                                  device float *hidden [[buffer(5)]],
                                  device const uint *ancestors [[buffer(6)]],
                                  device const uint *depths [[buffer(7)]],
                                  constant uint *p [[buffer(8)]],
                                  uint tid [[thread_position_in_grid]]) {
    const uint width = p[0];
    const uint group = p[1];
    const uint taps = p[2];
    const uint dilation = p[3];
    const uint history = p[4];
    const uint rows = p[5];
    if (tid >= width) {
        return;
    }
    const uint copies = width / group;
    const uint copy = tid / group;
    for (uint row = 0u; row < rows; ++row) {
        const uint depth = depths[row];
        const uint mask = ancestors[row];
        const uint at = row * width + tid;
        const float own = gated[at] * rms[row * copies + copy] * norm_conv[tid];
        float sum = weight[tid * taps + taps - 1u] * own;
        for (uint k = 1u; k < taps; ++k) {
            const uint lag = k * dilation;
            const float value = lag <= depth
                ? gated[tree_path_row(mask, depth - lag) * width + tid]
                    * rms[tree_path_row(mask, depth - lag) * copies + copy] * norm_conv[tid]
                : state[(history + depth - lag) * width + tid];
            sum += weight[tid * taps + (taps - 1u - k)] * value;
        }
        hidden[at] += gated[at] + sum / (1.0f + exp(-sum));
    }
}

// Advances the PLE convolution history along the accepted path.
// p = [wide, history, copies, hidden]
kernel void q4_ple_conv_commit_path(device const float *gated [[buffer(0)]],
                                    device const float *rms [[buffer(1)]],
                                    device const float *norm_conv [[buffer(2)]],
                                    device float *state [[buffer(3)]],
                                    device const uint *path [[buffer(4)]],
                                    constant uint *p [[buffer(5)]],
                                    uint tid [[thread_position_in_grid]]) {
    const uint width = p[0];
    const uint history = p[1];
    const uint copies = p[2];
    const uint hidden = p[3];
    if (tid >= width) {
        return;
    }
    const uint copy = tid / hidden;
    const uint len = path[0];
    for (uint j = 0u; j < history; ++j) {
        const int source = int(len) - int(history) + int(j);
        state[j * width + tid] = source < 0
            ? state[uint(source + int(history)) * width + tid]
            : gated[path[1u + uint(source)] * width + tid]
                * rms[path[1u + uint(source)] * copies + copy] * norm_conv[tid];
    }
}

// Attention q/k/v with tree RoPE positions and separate row cache slots.
kernel void q4_attn_qkv_tree_rows(device const float *q [[buffer(0)]],
                                  device const float *qw [[buffer(1)]],
                                  device float *qn [[buffer(2)]],
                                  device const float *k [[buffer(3)]],
                                  device const float *v [[buffer(4)]],
                                  device const float *kw [[buffer(5)]],
                                  device half *keys [[buffer(6)]],
                                  device half *values [[buffer(7)]],
                                  device const uint *p [[buffer(8)]],
                                  device const uint *positions [[buffer(9)]],
                                  device const uint *slots [[buffer(10)]],
                                  uint3 tgid [[threadgroup_position_in_grid]],
                                  uint3 local [[thread_position_in_threadgroup]]) {
    const uint tid = local.x;
    threadgroup float shared[8];
    const uint head_dim = p[0];
    const uint rotary = p[1];
    const float theta = as_type<float>(p[2]);
    const uint kv_dim = p[3];
    const uint heads = p[4];
    const uint q_stride = p[5];
    const uint row = tgid.x;
    const uint slot = tgid.y;
    const uint position = positions[row];
    const uint store = slots[row];
    const uint half_dim = rotary / 2u;
    const uint q_width = heads * head_dim;
    if (slot < heads) {
        device const float *src = q + row * q_stride + slot * head_dim * 2u;
        device float *dst = qn + row * q_width + slot * head_dim;
        float sum = 0.0f;
        for (uint index = tid; index < head_dim; index += 256u) {
            sum += src[index] * src[index];
        }
        const float scale = rsqrt(tree_group_sum(sum, shared, tid, 256u) / float(head_dim) + 1e-6f);
        for (uint index = tid; index < head_dim; index += 256u) {
            dst[index] = src[index] * scale * qw[index];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < half_dim) {
            const float inv = powr(theta, float(2u * tid) / float(rotary));
            const float angle = float(position) / inv;
            const float sine = sin(angle);
            const float cosine = cos(angle);
            const float first = dst[tid];
            const float second = dst[tid + half_dim];
            dst[tid] = first * cosine - second * sine;
            dst[tid + half_dim] = second * cosine + first * sine;
        }
        return;
    }
    const uint head = slot - heads;
    device const float *ksrc = k + row * kv_dim + head * head_dim;
    device half *kdst = keys + store * kv_dim + head * head_dim;
    float sum = 0.0f;
    for (uint index = tid; index < head_dim; index += 256u) {
        sum += ksrc[index] * ksrc[index];
    }
    const float scale = rsqrt(tree_group_sum(sum, shared, tid, 256u) / float(head_dim) + 1e-6f);
    for (uint index = tid; index < head_dim; index += 256u) {
        kdst[index] = half(ksrc[index] * scale * kw[index]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < half_dim) {
        const float inv = powr(theta, float(2u * tid) / float(rotary));
        const float angle = float(position) / inv;
        const float sine = sin(angle);
        const float cosine = cos(angle);
        const float first = float(kdst[tid]);
        const float second = float(kdst[tid + half_dim]);
        kdst[tid] = half(first * cosine - second * sine);
        kdst[tid + half_dim] = half(second * cosine + first * sine);
    }
    device const float *vsrc = v + row * kv_dim + head * head_dim;
    device half *vdst = values + store * kv_dim + head * head_dim;
    for (uint index = tid; index < head_dim; index += 256u) {
        vdst[index] = half(vsrc[index]);
    }
}

// Pools each tree row's own completed indexer block key along its path.
// p = [rows, idx_width, k_offset, dim, ratio, pairs, theta, eps]
kernel void qsa_pool_tree(device const float *qk [[buffer(0)]],
                          device const float *k_norm [[buffer(1)]],
                          device const float *open [[buffer(2)]],
                          device float *block_keys [[buffer(3)]],
                          device const uint *ancestors [[buffer(4)]],
                          device const uint *depths [[buffer(5)]],
                          device const uint *positions [[buffer(6)]],
                          constant uint *p [[buffer(7)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lsize [[threads_per_threadgroup]]) {
    threadgroup float sums[8];
    threadgroup float rotated[128];
    const uint rows = p[0];
    const uint qk_width = p[1];
    const uint k_offset = p[2];
    const uint dim = p[3];
    const uint ratio = p[4];
    const uint pairs = p[5];
    const float theta = as_type<float>(p[6]);
    const float eps = as_type<float>(p[7]);
    if (row >= rows || tid >= dim) {
        return;
    }
    const uint pos = positions[row];
    if ((pos + 1u) % ratio != 0u) {
        return;
    }
    const uint base = positions[0];
    const uint block_start = pos - (ratio - 1u);
    const uint mask = ancestors[row];
    float value = 0.0f;
    for (uint t = 0u; t < ratio; ++t) {
        const uint at = block_start + t;
        value += at >= base
            ? qk[tree_path_row(mask, at - base) * qk_width + k_offset + tid]
            : open[(at % ratio) * dim + tid];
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
        const float angle = float(block_start) / inv;
        const float sine = sin(angle);
        const float cosine = cos(angle);
        value = tid < pairs
            ? value * cosine - rotated[tid + pairs] * sine
            : value * cosine + rotated[tid - pairs] * sine;
    }
    block_keys[row * dim + tid] = value;
}

// History block scores for tree rows on the tensor pipe.
// p = [rows, max_blocks, heads, dim, ratio]
kernel void qsa_score_tree_hist(device float *q [[buffer(0)]],
                                device half *keys [[buffer(1)]],
                                device float *scores [[buffer(2)]],
                                device const uint *positions [[buffer(3)]],
                                constant uint *p [[buffer(4)]],
                                threadgroup float *scratch [[threadgroup(0)]],
                                uint tgid [[threadgroup_position_in_grid]],
                                uint tp [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr uint M = 32u;
    constexpr uint N = 64u;
    const uint rows = p[0];
    const uint max_blocks = p[1];
    const uint heads = p[2];
    const uint dim = p[3];
    const uint ratio = p[4];
    const uint blocks = min(positions[0] / ratio, max_blocks);
    if (blocks + (rows + ratio - 1u) / ratio <= p[5]) {
        return;
    }
    const uint n0 = tgid * N;
    if (n0 >= blocks) {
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
        auto qt = tensor(q + head * dim,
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
        if (m < rows && n0 + n < blocks) {
            scores[m * max_blocks + n0 + n] = sum_tile[i] / divisor;
        }
    }
}

// Tree block scores for blocks completed along each row's path.
// p = [rows, max_blocks, heads, dim, ratio]
kernel void qsa_score_tree_own(device const float *q [[buffer(0)]],
                               device const float *block_keys [[buffer(1)]],
                               device const uint *ancestors [[buffer(2)]],
                               device const uint *depths [[buffer(3)]],
                               device const uint *positions [[buffer(4)]],
                               device float *scores [[buffer(5)]],
                               constant uint *p [[buffer(6)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint max_blocks = p[1];
    const uint heads = p[2];
    const uint dim = p[3];
    const uint ratio = p[4];
    if (row >= rows) {
        return;
    }
    const uint blocks = min(positions[0] / ratio, max_blocks);
    if (blocks + (rows + ratio - 1u) / ratio <= p[5]) {
        return;
    }
    const uint base = positions[0];
    const uint dims = dim / 32u;
    const uint mask = ancestors[row];
    for (uint j = 0u; j < rows; ++j) {
        if ((mask & (1u << j)) == 0u) {
            continue;
        }
        const uint pos = base + depths[j];
        if ((pos + 1u) % ratio != 0u) {
            continue;
        }
        const uint block = pos / ratio;
        if (block >= max_blocks) {
            continue;
        }
        const uint begin = row * heads * dim;
        const uint kbegin = j * dim;
        float total = 0.0f;
        for (uint head = 0u; head < heads; ++head) {
            float product = 0.0f;
            for (uint i = 0u; i < dims; ++i) {
                const uint at = lane * dims + i;
                product += q[begin + head * dim + at] * block_keys[kbegin + at];
            }
            total += max(simd_sum(product), 0.0f);
        }
        if (lane == 0u) {
            scores[row * max_blocks + block] = total / sqrt(float(dim));
        }
    }
}

// Turns position-block selections into slot-block bitmaps plus row masks.
// p = [rows, words, ratio]
kernel void qsa_tree_remap(device uint *bitmap [[buffer(0)]],
                           device uint *attended [[buffer(1)]],
                           device const uint *ancestors [[buffer(2)]],
                           device const uint *depths [[buffer(3)]],
                           device const uint *positions [[buffer(4)]],
                           constant uint *p [[buffer(5)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint words = p[1];
    const uint ratio = p[2];
    if (row >= rows) {
        return;
    }
    const uint base = positions[0];
    const uint first = base / ratio;
    device uint *bits = bitmap + row * words;
    threadgroup uint chosen;
    if (tid == 0u) {
        uint mask = 0u;
        const uint path = ancestors[row];
        for (uint j = 0u; j < rows; ++j) {
            if ((path & (1u << j)) == 0u) {
                continue;
            }
            const uint block = (base + depths[j]) / ratio;
            if (block < words * 32u && ((bits[block >> 5u] >> (block & 31u)) & 1u) != 0u) {
                mask |= 1u << j;
            }
        }
        chosen = mask;
        attended[row] = mask;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint w0 = first >> 5u;
    const uint bit0 = first & 31u;
    for (uint w = tid; w < words; w += 256u) {
        if (w > w0) {
            bits[w] = 0u;
        } else if (w == w0) {
            const uint keep = bit0 == 0u ? 0u : ((1u << bit0) - 1u);
            bits[w] &= keep;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (uint j = 0u; j < rows; ++j) {
            if ((chosen & (1u << j)) != 0u) {
                const uint block = (base + j) / ratio;
                bits[block >> 5u] |= 1u << (block & 31u);
            }
        }
    }
}

// Compacts a row's bitmap blocks in ascending order for split attention.
// p = [rows, words]
kernel void qsa_tree_compact(device const uint *bitmap [[buffer(0)]],
                             device uint *blocks [[buffer(1)]],
                             device uint *counts [[buffer(2)]],
                             constant uint *p [[buffer(3)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint words = p[1];
    if (row >= rows || tid >= 256u) {
        return;
    }
    threadgroup uint totals[256];
    threadgroup uint bases[256];
    const uint per = (words + 255u) / 256u;
    const uint w0 = tid * per;
    const uint w1 = min(words, w0 + per);
    uint mine = 0u;
    for (uint w = w0; w < w1; ++w) {
        mine += popcount(bitmap[row * words + w]);
    }
    totals[tid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint i = 0u; i < 256u; ++i) {
            bases[i] = acc;
            acc += totals[i];
        }
        counts[row] = min(acc, 1024u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = bases[tid];
    device uint *out = blocks + row * 1024u;
    for (uint w = w0; w < w1; ++w) {
        uint bits = bitmap[row * words + w];
        while (bits != 0u) {
            if (at < 1024u) {
                out[at] = w * 32u + uint(ctz(bits));
            }
            ++at;
            bits &= bits - 1u;
        }
    }
}

// Turns position-block selections into slot masks and compacts them in one pass.
// p = [rows, words, ratio]
kernel void qsa_tree_remap_compact(device uint *bitmap [[buffer(0)]],
                                   device uint *attended [[buffer(1)]],
                                   device const uint *ancestors [[buffer(2)]],
                                   device const uint *depths [[buffer(3)]],
                                   device const uint *positions [[buffer(4)]],
                                   device uint *blocks [[buffer(5)]],
                                   device uint *counts [[buffer(6)]],
                                   constant uint *p [[buffer(7)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0];
    const uint words = p[1];
    const uint ratio = p[2];
    if (row >= rows) {
        return;
    }
    const uint base = positions[0];
    const uint first = base / ratio;
    device uint *bits = bitmap + row * words;
    threadgroup uint chosen;
    if (tid == 0u) {
        uint mask = 0u;
        const uint path = ancestors[row];
        for (uint j = 0u; j < rows; ++j) {
            if ((path & (1u << j)) == 0u) {
                continue;
            }
            const uint block = (base + depths[j]) / ratio;
            if (block < words * 32u && ((bits[block >> 5u] >> (block & 31u)) & 1u) != 0u) {
                mask |= 1u << j;
            }
        }
        chosen = mask;
        attended[row] = mask;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint w0 = first >> 5u;
    const uint bit0 = first & 31u;
    for (uint w = tid; w < words; w += 256u) {
        if (w > w0) {
            bits[w] = 0u;
        } else if (w == w0) {
            const uint keep = bit0 == 0u ? 0u : ((1u << bit0) - 1u);
            bits[w] &= keep;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (uint j = 0u; j < rows; ++j) {
            if ((chosen & (1u << j)) != 0u) {
                const uint block = (base + j) / ratio;
                bits[block >> 5u] |= 1u << (block & 31u);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint totals[256];
    threadgroup uint bases[256];
    const uint per = (words + 255u) / 256u;
    const uint fw0 = tid * per;
    const uint fw1 = min(words, fw0 + per);
    uint mine = 0u;
    for (uint w = fw0; w < fw1; ++w) {
        mine += popcount(bits[w]);
    }
    totals[tid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint i = 0u; i < 256u; ++i) {
            bases[i] = acc;
            acc += totals[i];
        }
        counts[row] = min(acc, 1024u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = bases[tid];
    device uint *out = blocks + row * 1024u;
    for (uint w = fw0; w < fw1; ++w) {
        uint mask = bits[w];
        while (mask != 0u) {
            if (at < 1024u) {
                out[at] = w * 32u + uint(ctz(mask));
            }
            ++at;
            mask &= mask - 1u;
        }
    }
}

// Split-key QSA attention over compact slot blocks with tree ancestor masks.
kernel void qsa_attn_gather_split_tree(device const float *q_in [[buffer(0)]],
                                       device const half *keys [[buffer(1)]],
                                       device const half *values [[buffer(2)]],
                                       device const uint *blocks [[buffer(3)]],
                                       device const uint *row_counts [[buffer(4)]],
                                       device float *partial_out [[buffer(5)]],
                                       device float *partial_stats [[buffer(6)]],
                                       device const uint *ancestors [[buffer(7)]],
                                       device const uint *attended [[buffer(8)]],
                                       device const uint *positions [[buffer(9)]],
                                       constant uint *p [[buffer(10)]],
                                       threadgroup uchar *raw [[threadgroup(0)]],
                                       uint3 tgid [[threadgroup_position_in_grid]],
                                       uint tp [[thread_index_in_threadgroup]]) {
    const uint CHUNKS = max(1u, p[10]);
    constexpr uint MAX_KEYS = 72u;
    const uint dim = p[0];
    const uint heads = p[1];
    const uint kv_dim = p[3];
    const uint q_stride = p[4];
    const uint rows = p[6];
    const uint ratio = p[7];
    const uint chunk = tgid.x;
    const uint kv_head = tgid.y;
    const uint row = p[9] + tgid.z;
    if (row >= rows || dim != 256u) {
        return;
    }
    const uint lane = tp & 31u;
    const uint warp = tp >> 5u;
    threadgroup float *scores = reinterpret_cast<threadgroup float *>(raw);
    threadgroup uint *mykeys = reinterpret_cast<threadgroup uint *>(scores + 8u * MAX_KEYS);
    const uint base = positions[0];
    const uint allowed_rows = ancestors[row] & attended[row];
    const uint total = min(row_counts[row], 1024u);
    const uint begin = (total * chunk) / CHUNKS;
    const uint end = (total * (chunk + 1u)) / CHUNKS;
    const uint nkeys = min((end - begin) * ratio, MAX_KEYS);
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
    for (uint i = tp; i < end - begin; i += 256u) {
        const uint block = blocks[row * 1024u + begin + i];
        const uint slot = i * ratio;
        for (uint r = 0u; r < ratio; ++r) {
            if (slot + r < MAX_KEYS) {
                mykeys[slot + r] = block * ratio + r;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const auto visible = [&](uint key) -> bool {
        if (key < base) {
            return true;
        }
        if (key >= base && key < base + rows) {
            return ((allowed_rows >> (key - base)) & 1u) != 0u;
        }
        return false;
    };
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
        if (visible(key)) {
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
            const uint sat = head_group * 4u * MAX_KEYS + i;
            scores[sat] = score0;
            scores[sat + MAX_KEYS] = score1;
            scores[sat + 2u * MAX_KEYS] = score2;
            scores[sat + 3u * MAX_KEYS] = score3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
        const bool v0ok = visible(k0);
        const bool v1ok = visible(k1);
        const bool v2ok = visible(k2);
        const bool v3ok = visible(k3);
        const float v0 = v0ok ? float(values[k0 * kv_dim + kv_head * dim + tp]) : 0.0f;
        const float v1 = v1ok ? float(values[k1 * kv_dim + kv_head * dim + tp]) : 0.0f;
        const float v2 = v2ok ? float(values[k2 * kv_dim + kv_head * dim + tp]) : 0.0f;
        const float v3 = v3ok ? float(values[k3 * kv_dim + kv_head * dim + tp]) : 0.0f;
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
        const float v = visible(key) ? float(values[key * kv_dim + kv_head * dim + tp]) : 0.0f;
        a0 = fma(scores[i], v, a0);
        a1 = fma(scores[MAX_KEYS + i], v, a1);
        a2 = fma(scores[2u * MAX_KEYS + i], v, a2);
        a3 = fma(scores[3u * MAX_KEYS + i], v, a3);
        a4 = fma(scores[4u * MAX_KEYS + i], v, a4);
        a5 = fma(scores[5u * MAX_KEYS + i], v, a5);
        a6 = fma(scores[6u * MAX_KEYS + i], v, a6);
        a7 = fma(scores[7u * MAX_KEYS + i], v, a7);
    }
    const uint baseout = ((chunk * rows + row) * heads + kv_head * 8u) * dim + tp;
    partial_out[baseout] = a0;
    partial_out[baseout + dim] = a1;
    partial_out[baseout + 2u * dim] = a2;
    partial_out[baseout + 3u * dim] = a3;
    partial_out[baseout + 4u * dim] = a4;
    partial_out[baseout + 5u * dim] = a5;
    partial_out[baseout + 6u * dim] = a6;
    partial_out[baseout + 7u * dim] = a7;
}

// Compacts accepted path K/V rows and commits QSA block and open keys.
// p = [kv_dim, dim, qk_width, k_offset, ratio]
kernel void q4_attn_commit_tree(device half *keys [[buffer(0)]],
                                device half *values [[buffer(1)]],
                                device const float *qk [[buffer(2)]],
                                device const float *block_keys [[buffer(3)]],
                                device half *qsa_keys [[buffer(4)]],
                                device float *qsa_open [[buffer(5)]],
                                device const uint *path [[buffer(6)]],
                                device const uint *positions [[buffer(7)]],
                                constant uint *p [[buffer(8)]],
                                uint channel [[thread_position_in_grid]]) {
    const uint kv_dim = p[0];
    if (channel >= kv_dim) {
        return;
    }
    const uint dim = p[1];
    const uint qk_width = p[2];
    const uint k_offset = p[3];
    const uint ratio = p[4];
    const uint len = path[0];
    const uint base = positions[0];
    const uint end = base + len;
    const uint open_start = (end / ratio) * ratio;
    for (uint i = 0u; i < len; ++i) {
        const uint row = path[1u + i];
        const uint src = base + row;
        const uint dst = base + i;
        keys[dst * kv_dim + channel] = keys[src * kv_dim + channel];
        values[dst * kv_dim + channel] = values[src * kv_dim + channel];
        const uint pos = dst;
        if (channel < dim) {
            if ((pos + 1u) % ratio == 0u) {
                qsa_keys[(pos / ratio) * dim + channel] = half(block_keys[row * dim + channel]);
            }
            if (pos >= open_start && pos < end) {
                qsa_open[(pos % ratio) * dim + channel] = qk[row * qk_width + k_offset + channel];
            }
        }
    }
}

// Streaming read bandwidth probe.
kernel void bw_read(device const float4 *src [[buffer(0)]],
                    device float *sink [[buffer(1)]],
                    constant uint *p [[buffer(2)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    const uint n = p[0];
    const uint stride = p[1] * 256u;
    uint i = tg * 256u + tid;
    float4 acc = float4(0.0f);
    for (; i < n; i += stride) {
        acc += src[i];
    }
    float s = acc.x + acc.y + acc.z + acc.w;
    if (tid == 0u) {
        sink[tg] = s;
    }
}
