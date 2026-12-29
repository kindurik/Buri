// Shared helpers for bit-exact skeletal (`boned_things.hlsli`) and ground-cover
// (`ground_plants.hlsli`) mesh shader replacements.
// Adapted from Tequila / Xiaohu (GPL-3.0-or-later) for Buri's UserData / descriptor ABI.
#ifndef LARP_TABLE_WORDS_HLSLI
#define LARP_TABLE_WORDS_HLSLI
#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[5]; };
ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
ByteAddressBuffer vertices_   : register(t3,   space1);

static const float TINY = 1.17549435e-38;
static const uint MAX_BYTE = 2147483584u;

// A buffer behind a word of a table.
struct Buf {
    uint slot, base;
    uint at(uint off) { uint a = base + off; return min(max(a, off), MAX_BYTE); }
    uint L(uint off) { ByteAddressBuffer b = ResourceDescriptorHeap[slot]; return b.Load(at(off)); }
    uint2 L2(uint off) { ByteAddressBuffer b = ResourceDescriptorHeap[slot]; return b.Load2(at(off)); }
    uint3 L3(uint off) { ByteAddressBuffer b = ResourceDescriptorHeap[slot]; return b.Load3(at(off)); }
    uint4 L4(uint off) { ByteAddressBuffer b = ResourceDescriptorHeap[slot]; return b.Load4(at(off)); }
};

Buf buf(uint w) {
    Buf b; const bool placed = (int)w < 0;
    b.slot = placed ? HEAP_VIEW_SLOT : min(w, NULL_SLOT);
    const uint shift = view_shifts.Load((placed ? 0u : min(w, 2097151u)) << 2);
    b.base = placed ? (w << 4) | ((w >> 26) & 12u) : shift;
    return b;
}

Buf cbv(uint w) {
    Buf b; const bool placed = (int)w < 0;
    b.slot = placed ? HEAP_VIEW_SLOT : min(w, NULL_SLOT);
    b.base = placed ? w << 4 : 0u;
    return b;
}

float mul0(float x, float r) { return x == 0 ? 0 : x * r; }
float2 mul0(float2 x, float r) { return select(x == 0, 0, x * r); }
float3 mul0(float3 x, float r) { return select(x == 0, 0, x * r); }
float len2(float3 v) { return mad(v.z, v.z, mad(v.x, v.x, v.y * v.y)); }
float unorm8(uint x) { precise float f = (float)x, s = f * 0.00390625 + f * 1.53186284e-05; return x == 255 ? 1 : s; }
float snorm16(int x) {
    float f = (float)(uint)(x < 0 ? -x : x);
    precise const float g = f * 3.05175781e-05 + f * 9.31350996e-10;
    return x <= -32767 ? -1 : x >= 32767 ? 1 : asfloat(asuint(g) | (x < 0 ? 0x80000000u : 0u));
}
uint bits(uint x, uint from, uint n) { return (x >> from) & ((1u << n) - 1u); }
float2 folded(float2 e, float z) { float w = saturate(-z); return select(e >= 0, -w, w) + e; }

// Round to nearest half, ties to even, matching the console title's conversion.
uint4 half_bits(float4 v) {
    const uint4 x = asuint(v), a = x & 0x7fffffffu, sign = (x >> 16) & 0x8000u;
    precise const float4 near = asfloat(a) + 0.5;
    const uint4 small = asuint(near) - 0x3f000000u, usual = min((a - 0x38000000u + 0xfffu + ((a >> 13) & 1u)) >> 13, 0x7c00u);
    return sign | select(a < 0x38800000u, small, select(a > 0x7f800000u, 0x7e00u, select(a >= 0x47800000u, 0x7c00u, usual)));
}
float4 halves(float4 v) { return f16tof32(half_bits(v)); }
uint4 half_words(float4 a, float4 b) { const uint4 g = half_bits(a), h = half_bits(b); return uint4(g.xz | g.yw << 16, h.xz | h.yw << 16); }
#endif
