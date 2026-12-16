// scattering_transmittance_system:CS_CloudDensityField 0908c3a85098c08c, compute, 4 x 4 x 4 cells.
//
// Fills a 3-D cloud density volume, four layers in its four channels. A cell's place q = (p + 0.5) / size
// gives a 2-D map coordinate uv = q.xy + slope * q.z. The map (saturated) holds per layer a coverage
// (r, g: layer 0 takes the larger of both, b: layer 1, a: layer 2 below half height, a second map's r:
// layer 3 from half height up), turned into density by a profile texture at (coverage, q.z). Each layer
// with a positive blur radius is the average of that at uv and at four diagonal taps radius texels away.
//
// The two table lists start at user data words 4 and 5. Each 32-byte
// descriptor occupies one 4-byte slot in t252.
// user data: 4:0/Table/0 5:1/Table/0
#include "view_heap_layout.hlsli"
ByteAddressBuffer lists : register(t252, space1);

// The console multiplies with v_mul_legacy_f32: here plain, which is the same where neither factor is 0
// or both are finite: (p + 0.5) is at least 0.5 and 1 / size at least 2^-32; a tap's offset is +-1 and its
// radius positive (or NaN, which both give as NaN). 0.2 times the sum is plain as in the translation.
// The console computes all four layers at every tap and keeps the one it blurs; here only that one.
// precise (Update 4): mad() at the console's FMA sites (the place and the taps), which the build compiles fused.

cbuffer UserData : register(b0, space0) { uint4 ud[4]; };
SamplerState map_sampler : register(s0, space0);
SamplerState profile_sampler : register(s1, space0);

static const float2 TAPS[4] = { float2(1, 1), float2(-1, 1), float2(-1, -1), float2(1, -1) };

struct Maps
{
    Texture2D<float4> map, map2, profile;
    float w;

    float profiled(float coverage, uint channel)
    {
        return profile.SampleLevel(profile_sampler, float2(coverage, w), 0)[channel];
    }
    // Layer `layer`'s density at uv. The console samples the profile only where the coverage is positive;
    // here always, keeping its choice by select (the same values, no branches).
    float layer_at(float2 uv, uint layer)
    {
        float4 a = saturate(map.SampleLevel(map_sampler, uv, 0));
        if (layer == 0)
            return select(a.x > 0 || a.y > 0, max(profiled(a.x, 0), profiled(a.y, 1)), 0.0f);
        if (layer == 1)
            return select(a.z > 0, profiled(a.z, 2), 0.0f);
        if (layer == 2)
            return select(a.w > 0, profiled(a.w, 3), 0.0f);
        float b = saturate(map2.SampleLevel(map_sampler, uv, 0).x);
        return select(b > 0, profiled(b, 3), 0.0f);
    }
};

// 64 x 1 x 1 numbered as the console's 4 x 4 x 4 (x fastest): no driver thread-ID swizzle.
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex)
{
    uint3 p = group * 4 + uint3(t & 3, (t >> 2) & 3, t >> 4);

    uint a = (ud[1].x >> 5) << 2;
    uint bTable = (ud[1].y >> 5) << 2;
    uint entry = lists.Load(a + 0xca0 / 8);
    bool placed = (entry >> 31) != 0;
    ByteAddressBuffer cs = ResourceDescriptorHeap[min(placed ? HEAP_VIEW_SLOT : entry, NULL_SLOT)];
    uint bs = placed ? entry << 4 : 0;
    uint3 size = cs.Load4(bs + 0x8e0).yzw;
    float2 slope = asfloat(cs.Load2(bs + 0xb18));
    float radius[4] = { asfloat(cs.Load(bs + 0xbc4)), asfloat(cs.Load(bs + 0xc34)),
                        asfloat(cs.Load(bs + 0xca4)), asfloat(cs.Load(bs + 0xd14)) };

    Maps m;
    m.map = ResourceDescriptorHeap[min(lists.Load(a + 0x880 / 8), NULL_SLOT)];
    m.map2 = ResourceDescriptorHeap[min(lists.Load(a + 0x760 / 8), NULL_SLOT)];
    m.profile = ResourceDescriptorHeap[min(lists.Load(a + 0x7c0 / 8), NULL_SLOT)];

    precise float3 texel = rcp(float3(size));
    precise float3 q = (float3(p) + 0.5f) * texel;
    m.w = q.z;
    precise float2 uv = mad(slope, q.z, q.xy);

    // At the cell itself layers 2 and 3 share one profile sample: the console takes a.w below half height
    // and the second map above.
    float d[4];
    {
        float4 a = saturate(m.map.SampleLevel(map_sampler, uv, 0));
        float b = saturate(m.map2.SampleLevel(map_sampler, uv, 0).x);
        bool low = m.w < 0.5f;
        float c = select(low, a.w, b);
        float4 pr = float4(m.profiled(a.x, 0), m.profiled(a.y, 1), m.profiled(a.z, 2), m.profiled(c, 3));
        d[0] = select(a.x > 0 || a.y > 0, max(pr.x, pr.y), 0.0f);
        d[1] = select(a.z > 0, pr.z, 0.0f);
        d[2] = select(low && c > 0, pr.w, 0.0f);
        d[3] = select(!low && c > 0, pr.w, 0.0f);
    }
    [unroll] for (uint layer = 0; layer < 4; layer++)
    {
        // All four taps stay at this height. The inactive layer is already zero.
        float r = radius[layer];
        if (!(r <= 0) && (layer < 2 || ((layer == 2) == (m.w < 0.5f))))
        {
            precise float sum = d[layer];
            [unroll] for (uint k = 0; k < 4; k++)
                sum += m.layer_at(mad(TAPS[k] * r, texel.xy, uv), layer);
            d[layer] = sum * asfloat(0x3e4ccccdu);
        }
    }

    RWTexture3D<float4> volume = ResourceDescriptorHeap[min(lists.Load(bTable), NULL_SLOT)];
    precise float4 density = float4(d[0], d[1], d[2], d[3]);
    volume[p] = density;
}
