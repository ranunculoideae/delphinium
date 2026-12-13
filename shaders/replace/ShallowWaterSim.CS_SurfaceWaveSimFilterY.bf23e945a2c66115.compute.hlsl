// ShallowWaterSim:CS_SurfaceWaveSimFilterY bf23e945a2c66115, compute, 16 x 16.
//
// The tile holds the field (its pixel coordinates passed through float and back, as the console does);
// then the smoothing runs along y (shallow_water_filter.hlsli).
//
// Interface (the translation's): user data b0 space0, 12 dwords: the host slots of the table's entries and the
// constants' byte in the heap view in dwords 8-11 (`user data:`). Table: +0 field, +0x20 output, +0x60 CBV
// constants (the field's size at 0x20).
// Out-of-size pixels are loaded anyway (0 outside the view) and replaced by 0: no branches.
// user data: 8:0/Other(267)/24 9:0/Other(268)/24 10:0/Other(267)/0 11:0/Other(267)/8

#include "shallow_water_filter.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[3]; };

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex)
{
    ByteAddressBuffer cc = ResourceDescriptorHeap[ud[2].x]; // table byte 0x60, at byte ud[2].y
    int2 size = cc.Load2(ud[2].y + 0x20);
    {
        Texture2D<float4> field = ResourceDescriptorHeap[ud[2].z]; // 0
        [unroll(2)] for (uint i = t; i < SIDE * SIDE; i += 256)
        {
            int2 q = int2(float2(entry_pixel(group.xy, i)));
            tile[i] = select(inside(q, size), field.Load(int3(q, 0)).x, 0.0f);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 xy = uint2(t & 15, t >> 4);
    int2 pixel = int2(group.xy * 16 + xy);
    RWTexture2D<float4> output = ResourceDescriptorHeap[ud[2].w]; // 0x20
    output[pixel] = smoothed(int2(xy) + 2, int2(0, 1), pixel, size);
}
