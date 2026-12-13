// ShallowWaterSim:CS_SurfaceWaveSimFilterX 7f0a02863046f2cf, compute, 16 x 16.
//
// The tile holds the field blended from the previous one: b + f (a - b) with a the current field at the
// pixel, b the previous field at the pixel less a whole-texel shift, f = frac(saturate(k)); then the
// smoothing runs along x (shallow_water_filter.hlsli).
//
// Interface (the translation's): user data b0 space0, 16 dwords: the host slots of the table's entries and the
// constants' bytes in the heap view in dwords 8-14 (`user data:`). Table: +0 previous field, +0x20 current field, +0x40 output, +0x60 and +0x80 CBV constants (k at 0x20 of the
// first; of the second the shift's two spans at 0x00, cell sizes at 0x18, the field's size at 0x20).
// The shift multiplies a span by 1 / size with v_mul_legacy_f32, guarded here as in the translation.
// Out-of-size pixels are loaded anyway (0 outside the view) and replaced by 0: no branches.

#include "shallow_water_filter.hlsli"

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
ByteAddressBuffer table_lists : register(t252, space1);
// A table's list word for the entry at byte b (the user data's table dword), and, as the host makes slot words,
// its view's slot and first byte: the heap view's where bit 31 says its bytes lie there.
uint list_word(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }
uint list_slot(uint e) { return (e >> 31u) != 0u ? HEAP_VIEW_SLOT : e; }
uint list_at(uint e) { return (e >> 31u) != 0u ? e << 4u : 0u; }

float mul_legacy(float a, float b) { return select(a == 0 || b == 0, 0.0f, a * b); }

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex)
{
    ByteAddressBuffer cf = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x60u))]; // table byte 0x60
    ByteAddressBuffer cg = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x80u))]; // 0x80
    uint bf = list_at(list_word(ud[1].x, 0x60u)), bg = list_at(list_word(ud[1].x, 0x80u));
    int2 size = cg.Load2(bg + 0x20);
    {
        Texture2D<float4> previous = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x0u))]; // 0
        Texture2D<float4> current = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x20u))];  // 0x20
        float4 span = asfloat(cg.Load4(bg));
        float2 cell = asfloat(cg.Load2(bg + 0x18));
        precise float2 d = span.zw - span.xy;
        precise float2 r = rcp(cell);
        int2 shift = int2(mul_legacy(d.x, r.x), mul_legacy(d.y, r.y));
        float f = frac(saturate(asfloat(cf.Load(bf + 0x20))));
        [unroll(2)] for (uint i = t; i < SIDE * SIDE; i += 256)
        {
            int2 q = entry_pixel(group.xy, i), o = q - shift;
            float a = select(inside(q, size), current.Load(int3(q, 0)).x, 0.0f);
            float b = select(inside(o, size), previous.Load(int3(o, 0)).x, 0.0f);
            precise float blend = mad(f, a - b, b);
            tile[i] = blend;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 xy = uint2(t & 15, t >> 4);
    int2 pixel = int2(group.xy * 16 + xy);
    RWTexture2D<float4> output = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x40u))]; // 0x40
    output[pixel] = smoothed(int2(xy) + 2, int2(1, 0), pixel, size);
}
