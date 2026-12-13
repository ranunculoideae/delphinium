// 53bf43a0abccda0e, compute (postfx:CS_DepthUpscale), written by hand.
//
// Each thread of an 8 x 8 group owns one pixel p of the output. Inside the size (w, h) in the first two
// dwords of the table's constants, it gathers the red channel of the 2 x 2 texels of the source around
// the pixel's centre in normalised coordinates, (p + 0.5) / (w, h), with the console's sampler
// (immediate s0), and writes their maximum to all four channels of the output image.
//
// Bindings: the host slots of the entries of the table at root parameter 1 in user data (`user data:` below,
// as the loader prints the interface): the constants' (table dword 16) in dword 8 and their byte in the heap
// view in 9, the source's (Texture2D, dword 0) in 10, the output's (RWTexture2D, dword 8) in 11.
// user data: 8:1/Other(267)/16 9:1/Other(268)/16 10:1/Other(267)/0 11:1/Other(267)/8
//
// Where it departs from the console code, and why the result is the same:
// - The console multiplies with v_mul_legacy_f32 (0 times anything is 0). Neither factor can be 0, an
//   infinity or a NaN here: p + 0.5 is at least 0.5 and at most 2^32, and 1 / w is of a w from 1 (w > p.x)
//   to 2^32, a normal float from 2^-32 to 1. So the plain product is the legacy one, bit for bit.
// - The reciprocal is the host's (v_rcp_f32, as the translation's 1 / x); the console's v_rcp_iflag_f32
//   is within the same tolerance of the exact quotient (the validator's "within approximations").
// - The maximum is taken in the console's order (max3 of the first three, then the fourth).
cbuffer UserData : register(b0, space0) { uint4 ud[3]; }
SamplerState s0 : register(s0, space0);

// The console's 8 x 8 group as one row of 64 threads, thread i at (i % 8, i / 8): the console's lane order,
// and the driver adds no 2D thread-id swizzle (10 instructions on gfx11) to the program.
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint i : SV_GroupIndex)
{
    uint2 p = group.xy * 8 + uint2(i & 7, i >> 3);
    ByteAddressBuffer constants = ResourceDescriptorHeap[ud[2].x];
    uint2 size = constants.Load2(ud[2].y);
    if (p.x >= size.x || p.y >= size.y)
        return;
    // precise: as the console rounds, each operation on its own (no fast-math rewrites).
    precise float2 uv = (float2(p) + 0.5f) * rcp(float2(size));
    Texture2D<float4> source = ResourceDescriptorHeap[ud[2].z];
    float4 g = source.GatherRed(s0, uv);
    float m = max(max(max(g.x, g.y), g.z), g.w);
    RWTexture2D<float4> output = ResourceDescriptorHeap[ud[2].w];
    output[p] = m.xxxx;
}
