// water_compressed_simulation_rendertarget:CS_MinMax_Int_SinglePlane_Parallel bdf438d5731d36cc, compute, 64.
//
// A group takes an n x n block of a field (block = group id). It finds the block's least and greatest
// value: the console takes the bits of value + 1000 as unsigned (ds_min_u32 / ds_max_u32 into LDS that
// lane 0 sets to the bits of 1500 and 500). If the span is above 1e-5 every value becomes
// min(k, round_ne((v - least) * scale)), scale = k / span, else 0, written in a row of the output at
// (n * n * group.x + i, group.y). Lane 0 writes the least and greatest, each (x + e) / 2e * m rounded and
// clamped to m, at the group's place in a second output, as (least, greatest, least, least).
//
// Interface (the translation's): user data b0 space0, 16 dwords: the host slots of the table's entries and the
// constants' byte in the heap view in dwords 8-12 (`user data:`). Table: +0 field, +0x40 quantized row, +0x60 bounds, +0x80 CBV constants (n at 0x8, m at 0xc, k at 0x10,
// e at 0x14).
//
// Here each lane keeps its own bounds over its values and meets the others' through two LDS atomics after
// its loop (LDS set by lane 0 behind a barrier): the same bounds. A value's place (i % n, i / n) steps by
// (64 % n, 64 / n) with a carry instead of a division per value. The quantizing loop loads even when the
// span is flat and then writes 0. As in the translation a loop stops a
// thread after 4096 rounds; then i stays below 2^19 and nothing wraps.
// v_mul_legacy_f32: guarded (0 times anything is +0), but where a factor is a constant.


#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
ByteAddressBuffer table_lists : register(t252, space1);
// A table's list word for the entry at byte b (the user data's table dword), and, as the host makes slot words,
// its view's slot and first byte: the heap view's where bit 31 says its bytes lie there.
uint list_word(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }
uint list_slot(uint e) { return (e >> 31u) != 0u ? HEAP_VIEW_SLOT : e; }
uint list_at(uint e) { return (e >> 31u) != 0u ? e << 4u : 0u; }

float mul_legacy(float a, float b) { return select(a == 0 || b == 0, 0.0f, a * b); }
// v_cvt_u32_f32: a NaN or below 0 is 0, from 2^32 up all ones (a host's float-to-uint leaves those undefined).
uint cvt_u32(float f) { return f >= 4294967296.0f ? ~0u : (f > 0.0f ? uint(f) : 0u); }

// (j % n, j / n) for j <= 64, inv = 1 / n: the float quotient is exact or, at a multiple of n, one short.
uint2 place(uint j, uint n, float inv)
{
    precise float quotient = float(j) * inv;
    uint q = uint(quotient);
    uint r = j - q * n;
    bool over = r >= n;
    return uint2(r - select(over, n, 0u), q + over);
}

static const uint ROUNDS = 4096;
// Bits of value + 1000: [0] the greatest, [2] the least. A lane adds its own through slot (i >> 31), always
// 0 (i stays below 2^19): an address the compiler cannot see is the same in every lane, which keeps it
// from making the two atomics a pair of wave reductions.
groupshared uint bounds[4];

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex)
{
    ByteAddressBuffer cb = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x80u))]; // table byte 0x80
    uint base = list_at(list_word(ud[1].x, 0x80u));
    uint2 nm = cb.Load2(base + 0x8);
    uint n = nm.x, count = n * n;
    uint2 corner = n * group.xy;
    precise float inv = rcp(float(max(n, 1u))); // n = 0 runs no rounds
    uint2 step = place(64, n, inv), start = place(t, n, inv);
    Texture2D<float4> field = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x0u))]; // 0

    if (t == 0)
    {
        bounds[0] = asuint(500.0f);
        bounds[2] = asuint(1500.0f);
    }
    GroupMemoryBarrierWithGroupSync();
    uint hi = 0, lo = ~0u;
    uint i = t;
    uint2 at = start;
    bool done = i >= count;
    for (uint r = 0; r < ROUNDS && !done; r++)
    {
        float v = field.Load(int3(corner + at, 0)).x;
        precise float lifted = v + 1000.0f;
        // A NaN keeps its bits, quieted, as through the console's v_add_f32 (a host may give one of its own,
        // whose sign decides against the other values' bits).
        uint u = isnan(v) ? asuint(v) | 0x400000u : asuint(lifted);
        hi = max(hi, u);
        lo = min(lo, u);
        at += step;
        bool carry = at.x >= n;
        at += select(carry, uint2(-n, 1), 0u);
        i += 64;
        done = i >= count;
    }
    InterlockedMax(bounds[i >> 31], hi);
    InterlockedMin(bounds[2 + (i >> 31)], lo);
    GroupMemoryBarrierWithGroupSync();
    if (!done)
        return;

    precise float least = asfloat(bounds[2]) - 1000.0f, greatest = asfloat(bounds[0]) - 1000.0f;
    precise float span = greatest - least;
    bool flat = 1e-5f >= span;
    uint2 ke = cb.Load2(base + 0x10);
    uint k = ke.x;
    precise float scale = mul_legacy(float(k), rcp(span));
    RWTexture2D<float4> row = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x40u))]; // 0x40
    uint x = corner.x * n;
    i = t;
    at = start;
    done = i >= count;
    for (uint r2 = 0; r2 < ROUNDS && !done; r2++)
    {
        float v = field.Load(int3(corner + at, 0)).x;
        precise float level = round(mul_legacy(v - least, scale));
        uint q = select(flat, 0u, min(k, cvt_u32(level)));
        row[uint2(x + i, group.y)] = asfloat(q);
        at += step;
        bool carry = at.x >= n;
        at += select(carry, uint2(-n, 1), 0u);
        i += 64;
        done = i >= count;
    }
    if (!done || t != 0)
        return;

    float e = asfloat(ke.y);
    float m = float(nm.y);
    precise float twice = e + e;
    precise float r = rcp(twice);
    precise float lq = least + e, gq = greatest + e;
    precise float al = round(mul_legacy(mul_legacy(lq, r), m)), ag = round(mul_legacy(mul_legacy(gq, r), m));
    uint ql = min(cvt_u32(al), nm.y), qg = min(cvt_u32(ag), nm.y);
    RWTexture2D<float4> out_bounds = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x60u))]; // 0x60
    out_bounds[group.xy] = asfloat(uint4(ql, qg, ql, ql));
}
