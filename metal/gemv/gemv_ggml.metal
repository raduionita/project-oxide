// Native GGUF block GEMV. One simdgroup owns one output row.
#include <metal_stdlib>
using namespace metal;

constant float kIq4Nl[16] = {
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
};

inline float ggml_f16(ushort bits) {
    return float(as_type<half>(bits));
}

inline ushort ggml_u16(device const uchar *p, uint at) {
    return ushort(p[at]) | ushort(p[at + 1]) << 8;
}

inline float ggml_f16_at(device const uchar *p, uint at) {
    return ggml_f16(ggml_u16(p, at));
}

inline float ggml_bf16_at(device const uchar *p, uint at) {
    return as_type<float>(uint(ggml_u16(p, at)) << 16);
}

inline float ggml_value(device const uchar *b, uint kind, uint at) {
    if (kind == 0) {
        uint v = uint(b[at * 4]) | uint(b[at * 4 + 1]) << 8 | uint(b[at * 4 + 2]) << 16 |
                 uint(b[at * 4 + 3]) << 24;
        return as_type<float>(v);
    }
    if (kind == 1) return ggml_f16_at(b, at * 2);
    if (kind == 30) return ggml_bf16_at(b, at * 2);
    if (kind == 2) {
        uint q = (uint(b[2 + at % 16]) >> (4 * (at / 16))) & 15u;
        return ggml_f16_at(b, 0) * float(int(q) - 8);
    }
    if (kind == 8) {
        return ggml_f16_at(b, 0) * float(as_type<char>(b[2 + at]));
    }
    if (kind == 20) {
        uint q = (uint(b[2 + at % 16]) >> (4 * (at / 16))) & 15u;
        return ggml_f16_at(b, 0) * kIq4Nl[q];
    }
    if (kind == 12 || kind == 13) {
        uint group = (at % 256) / 32;
        uint lane = at % 32;
        uint s;
        uint m;
        if (group < 4) {
            s = uint(b[4 + group]) & 63u;
            m = uint(b[8 + group]) & 63u;
        } else {
            s = (uint(b[8 + group]) & 15u) | ((uint(b[group]) >> 6) << 4);
            m = (uint(b[8 + group]) >> 4) | ((uint(b[4 + group]) >> 6) << 4);
        }
        uint codes = kind == 13 ? 48u : 16u;
        uint q = (uint(b[codes + (group / 2) * 32 + lane]) >> ((group % 2) * 4)) & 15u;
        if (kind == 13) q |= ((uint(b[16 + lane]) >> group) & 1u) << 4;
        return ggml_f16_at(b, 0) * float(s) * float(q) -
               ggml_f16_at(b, 2) * float(m);
    }
    if (kind == 14) {
        uint part = at / 128;
        uint rest = at % 128;
        uint quarter = rest / 32;
        uint pos = rest % 32;
        uint lo = (uint(b[part * 64 + (quarter & 1) * 32 + pos]) >> ((quarter >> 1) * 4)) & 15u;
        uint hi = (uint(b[128 + part * 32 + pos]) >> (2 * quarter)) & 3u;
        return ggml_f16_at(b, 208) *
               float(as_type<char>(b[192 + part * 8 + 2 * quarter + pos / 16])) *
               float(int(lo | (hi << 4)) - 32);
    }
    if (kind == 23) {
        uint group = (at % 256) / 32;
        uint lane = at % 32;
        uint sh = uint(b[2]) | uint(b[3]) << 8;
        uint lo = (uint(b[4 + group / 2]) >> (4 * (group % 2))) & 15u;
        uint hi = (sh >> (2 * group)) & 3u;
        uint q = (uint(b[8 + 16 * group + lane % 16]) >> (4 * (lane / 16))) & 15u;
        return ggml_f16_at(b, 0) * float(int(lo | (hi << 4)) - 32) * kIq4Nl[q];
    }
    return 0.0f;
}

kernel void gemv_ggml(device const uchar *weights [[buffer(0)]],
                      device const float *x [[buffer(1)]],
                      device float *y [[buffer(2)]],
                      constant uint &cols [[buffer(3)]],
                      constant uint &rows [[buffer(4)]],
                      constant uint &kind [[buffer(5)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    if (row >= rows) return;
    uint elems = 1;
    uint bytes = 4;
    if (kind == 1 || kind == 30) {
        elems = 1;
        bytes = 2;
    } else if (kind == 2 || kind == 20) {
        elems = 32;
        bytes = 18;
    } else if (kind == 8) {
        elems = 32;
        bytes = 34;
    } else if (kind == 12) {
        elems = 256;
        bytes = 144;
    } else if (kind == 13) {
        elems = 256;
        bytes = 176;
    } else if (kind == 14) {
        elems = 256;
        bytes = 210;
    } else if (kind == 23) {
        elems = 256;
        bytes = 136;
    }
    uint blocks = cols / elems;
    device const uchar *rowp = weights + uint(row) * uint(blocks) * bytes;
    float acc = 0.0f;
    for (uint b = lane; b < blocks; b += 32) {
        device const uchar *block = rowp + b * bytes;
        uint base = b * elems;
        for (uint i = 0; i < elems; ++i) {
            acc += ggml_value(block, kind, i) * x[base + i];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}
