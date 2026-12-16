#ifndef SHADOW_ALPHA_TEST_INCLUDED
#define SHADOW_ALPHA_TEST_INCLUDED

// The alpha test of a non-opaque shadow caster: the candidate body of every walk (C .. J, the
// translation's block from the opaque test to the decision) of the RTShadowTrace32 programs, one
// function for all their sites. Each site's own body, as the translation has it with the query's
// fields in place of the walk's reads, evaluated, is this function of the candidate, the ray and the
// user-data dword the program finds its tables from; a program's translation computes the hit point
// and the texture coordinates either with rounded products and sums or with multiply-adds
// (SHADOW_ALPHA_MAD, which a file defines as 1 before including this), and this keeps each
// program's arithmetic.
//
// The including file declares what the translation reads through: `table_lists` (t252 space1),
// `view_shifts` (t253 space1), `heap_ByteAddressBuffer` and `heap_Texture2D_float4`.
//
// What it reads of the walk, from the query: the candidate's t (CandidateTriangleRayT), the
// instance +48 (CandidateInstanceID), +52 (CandidateInstanceContributionToHitGroupIndex), the
// triangle +48 (CandidateGeometryIndex << 8); node pointers it tests only for != 0 are 1, and the
// walk's own tests of the candidate (t >= t min, t < t max, the face cull), which every candidate of a
// query has passed, are true. Its first-lane reads (v_readfirstlane: on the console the wave is at
// one instance) are the lane's own value, and the texture is indexed per lane.

#ifndef SHADOW_ALPHA_MAD
#define SHADOW_ALPHA_MAD 0
#endif

// A raw view of the table at the user-data dword: the view in its heap slot (read from the table
// lists, t252) and the bytes its raw view begins before the title's (t253).
struct ShadowView
{
    ByteAddressBuffer buffer;
    uint shift;
};

ShadowView shadow_view(uint ud, uint at)
{
    uint entry = table_lists.Load<uint>((min((((ud + at) >> 5u) << 2u), 2147483584u) >> 2u) * 4 + 0);
    ShadowView v;
    v.buffer = heap_ByteAddressBuffer(min(entry, NULL_SLOT));
    v.shift = view_shifts.Load<uint>((min((min(entry, 2097151u) << 2u), 2147483584u) >> 2u) * 4 + 0);
    return v;
}

// The dword at byte `offset` of the view, as the translation reads it (an offset the shift takes
// past 2^32 is read unshifted).
uint shadow_load(ShadowView v, uint offset)
{
    uint at = offset + v.shift;
    return v.buffer.Load<uint>((min(((at < v.shift) ? offset : at), 2147483584u) >> 2u) * 4 + 0);
}

// The three views the test reads: the records R (table +0x100, 116 bytes each), the instances' records
// (+0x20, 68 bytes each) and their texture coordinate matrices (+0x2A0, 32 bytes each).
struct ShadowCasters
{
    ShadowView records;
    ShadowView instances;
    ShadowView matrices;
};

ShadowCasters shadow_casters(uint ud)
{
    ShadowCasters c;
    c.records = shadow_view(ud, 256u);
    c.instances = shadow_view(ud, 32u);
    c.matrices = shadow_view(ud, 672u);
    return c;
}

// The bits of f as a 16-bit float, to nearest even as the console narrows, in the translator's form
// from before it narrowed toward zero: a normal half on the bits, a denormal one by the host's float
// add, an overflow infinity, a NaN 0x7E00 with f's sign. The translation this file came from kept a
// NaN's payload; the test reads the half as a float, where every NaN compares false.
uint shadow_f16(float f)
{
    uint x = asuint(f);
    uint a = x & 2147483647u;
    uint normal = min(((a + 3355447295u) + ((x >> 13u) & 1u)) >> 13u, 31744u);
    precise float sum = asfloat(a) + 0.5f;
    uint h = (a < 947912704u) ? (asuint(sum) - 1056964608u) : normal;
    return ((a > 2139095040u) ? 32256u : h) | ((x >> 16u) & 32768u);
}

// A component of the hit point, origin + t · direction.
float shadow_point(float t, float direction, float origin)
{
    if (SHADOW_ALPHA_MAD)
    {
        return mad(t, direction, origin);
    }
    precise float p = direction * t;
    precise float s = p + origin;
    return s;
}

// Whether the candidate commits: where the record says it is alpha tested, the texture's channel 1 at
// the hit point (as a 16-bit float) reaches the record's threshold; else the record's own test.
bool shadow_alpha_commits(ShadowCasters c, float t, uint instance_id, uint contribution, uint geometry,
                          float3 origin, float3 direction, SamplerState s)
{
    // The record of the candidate: instance +52 & 0x3FFF plus the geometry index.
    uint record = (16383u & contribution) + ((geometry << 8u) >> 8u);
    uint decision; // all ones: commit
    if (0u == (32u & shadow_load(c.records, record * 116u + 4u)))
    {
        decision = (3u == (7u & shadow_load(c.records, record * 116u))) ? 4294967295u : 0u;
    }
    else
    {
        float3 p = float3(shadow_point(t, direction.x, origin.x), shadow_point(t, direction.y, origin.y),
                          shadow_point(t, direction.z, origin.z));
        uint instance = ((instance_id >> 10u) & 8191u) * 68u;
        uint matrix = ((shadow_load(c.instances, instance + 60u) >> 16u) + (1023u & instance_id)) << 5u;
#ifdef SHADOW_MATRIX_ROWS
        // The index fits in 16 bits plus a 10-bit offset. Even with
        // the raw view's 0..12 byte shift, both rows fit below 2^22.
        uint at = matrix + c.matrices.shift;
        float4 row0 = asfloat(c.matrices.buffer.Load4(at));
        float4 row1 = asfloat(c.matrices.buffer.Load4(at + 16u));
        float m[8] = { row0.x, row0.y, row0.z, row0.w, row1.x, row1.y, row1.z, row1.w };
#else
        float m[8];
        [unroll] for (uint k = 0u; k < 8u; k++)
        {
            m[k] = asfloat(shadow_load(c.matrices, matrix + 4u * k));
        }
#endif
        float2 uv;
        if (SHADOW_ALPHA_MAD)
        {
            uv = float2(mad(m[0], p.x, mad(m[1], p.y, mad(m[2], p.z, m[3]))),
                        mad(m[4], p.x, mad(m[5], p.y, mad(m[6], p.z, m[7]))));
        }
        else
        {
            precise float u = (m[0] * p.x + m[1] * p.y) + (m[2] * p.z + m[3]);
            precise float v = (m[4] * p.x + m[5] * p.y) + (m[6] * p.z + m[7]);
            uv = float2(u, v);
        }
        uint texture = min(min(((shadow_load(c.instances, instance + 48u) << 5u) >> 5u), TITLE_LIMIT), NULL_SLOT);
        float4 texel = heap_Texture2D_float4(NonUniformResourceIndex(texture)).SampleLevel(s, uv, 0.0f);
        // The texel's second channel as the 16-bit float the console packs it to (its first channel's,
        // packed below it, is not read).
        float alpha = f16tof32(shadow_f16(texel.y));
        float threshold = asfloat(shadow_load(c.records, record * 116u + 84u));
        decision = (alpha >= threshold) ? 4294967295u : 0u;
    }
    return 4294967295u == decision;
}

#endif
